//! What a consumer that ends its process under a guest (a VM's suspend) uses before the end and
//! after the next start, under a device cfg, on every device of the cfg's kind: the wait before
//! it reads the device's memory out ([`Device::wait_idle`]), false at its timeout while a command
//! buffer is held, true once it retired, `Error::Quiesced` after a quiesce; and an event's value
//! kept across it ([`Event::restore_signaled_value`](crate::Event::restore_signaled_value)): read
//! back as set, a wait for it met at once, and the next GPU signal above it valid usage, its value
//! reached.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::labels::Label;
    use crate::{Device, DeviceOptions, Error};
    use std::time::{Duration, Instant};

    /// How long a wait that should end at once may take.
    const PATIENCE: Duration = Duration::from_secs(30);

    /// Recreate the Vulkan device, restore sibling blocks in reverse order and use their
    /// captured addresses again. The contents are restored by the consumer, as a VM does.
    #[test]
    fn captured_blocks_replay_on_a_fresh_device_with_their_exact_addresses() {
        use crate::tests::command::on_device::{fill, finished, within, word};
        use crate::{Gauges, MemoryClass};
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty());
        for (name, physical) in &devices {
            let captures = {
                let device = Device::new(physical, DeviceOptions::default()).expect("device");
                if !device.buffer_device_address_capture_replay() {
                    println!("SKIPPED {name}: no address capture/replay");
                    continue;
                }
                let counters = device.counters();
                let mut captures = Vec::new();
                for class in [MemoryClass::Shared, MemoryClass::Private]
                    .into_iter()
                    .cycle()
                    .take(12)
                {
                    let block = device.take_block(class, 16 << 20).expect("block");
                    captures.push((block.capture_info().expect("capture"), block));
                }
                let captures = captures
                    .into_iter()
                    .map(|(cap, block)| {
                        device.release_block(block).expect("release");
                        cap
                    })
                    .collect::<Vec<_>>();
                drop(device);
                within("capture device teardown", || {
                    counters.gauges() == Gauges::default()
                });
                captures
            };
            let device = Device::new(physical, DeviceOptions::default()).expect("fresh device");
            let queue = device.new_command_queue(4).expect("queue");
            // Startup creates host-only buffers before the saved guest blocks are restored.
            // Keep these alive: replay must not collide with their address space.
            let local_shared = device
                .take_local_block(MemoryClass::Shared, 16 << 20)
                .expect("local shared");
            let local_private = device
                .take_local_block(MemoryClass::Private, 16 << 20)
                .expect("local private");
            assert!(local_shared.capture_info().is_none());
            assert!(local_private.capture_info().is_none());
            let replay = device.hold_block_replay();
            let mut restored = Vec::new();
            for (index, cap) in captures.into_iter().enumerate().rev() {
                let block = device.take_block_replayed(cap).expect("replay");
                assert_eq!(
                    block.gpu_address,
                    Some(cap.gpu_address),
                    "{name}: block {index}"
                );
                assert_eq!(block.capture_info().expect("recapture"), cap, "{name}");
                let buffer = device.new_buffer(block.id, 0, 65536, None).expect("buffer");
                let command = queue.command_buffer().expect("command");
                let value = 0x1234_5670 + index as u32;
                fill(&command, &buffer, value);
                command.commit().expect("commit");
                finished(name, &command);
                assert_eq!(command.error(), None, "{name}");
                if block.class == MemoryClass::Shared {
                    assert_eq!(word(&buffer), value, "{name}: replayed shared bytes");
                }
                println!(
                    "{name}: replayed {index} {:?} at {:#x}",
                    cap.class, cap.gpu_address
                );
                restored.push((block, buffer));
                // Reconstruction performs CPU work between blocks. No background reserve
                // may claim a not-yet-restored address during that interval.
                std::thread::sleep(Duration::from_millis(20));
                let gauges = device.counters().gauges();
                assert_eq!(
                    gauges.shared_reserve_bytes, 0,
                    "{name}: shared reserve during replay"
                );
                assert_eq!(
                    gauges.private_reserve_bytes, 0,
                    "{name}: private reserve during replay"
                );
            }
            drop(replay);
            within("reserve restarts after replay", || {
                let gauges = device.counters().gauges();
                gauges.shared_reserve_bytes > 0 && gauges.private_reserve_bytes > 0
            });
        }
    }

    /// A buffer's linear texture must not alias capture/replay memory, even when its pitch
    /// otherwise fits. GPU writes to the buffer are visible through the copied image.
    #[test]
    fn captured_buffer_textures_copy_gpu_written_bytes_without_linear_aliasing() {
        use crate::tests::command::on_device::{each_device, finished};
        use crate::texture::TextureObject;
        use crate::{
            IndexClass, MemoryClass, PixelFormat, Region, TextureDescriptor, TexturePlace,
            TextureType, TextureUsage,
        };
        each_device(Label::CapturedTexture, |name, _, device| {
            if !device.buffer_device_address_capture_replay() {
                println!("SKIPPED {name}: no address capture/replay");
                return;
            }
            let block = device
                .take_block(MemoryClass::Shared, 65536)
                .expect("block");
            assert!(block.capture_info().is_some());
            let buffer = device.new_buffer(block.id, 0, 65536, None).expect("buffer");
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 4);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            device
                .grant_indices(IndexClass::Texture, 4096, 2)
                .expect("indices");
            let pitch = 256_u64.next_multiple_of(
                device
                    .minimum_linear_texture_alignment(d.pixel_format)
                    .expect("alignment"),
            );
            let texture = buffer
                .new_texture(&d, Some(4096), 0, pitch)
                .expect("texture");
            assert!(
                texture.copied_over().is_some(),
                "{name}: no linear capture-memory alias"
            );
            let output = device.new_texture(&d, Some(4097)).expect("output");
            let queue = device.new_command_queue(4).expect("queue");
            let before = device.counters().metrics().over_copies_image_memory;
            for value in [0x35, 0xA7] {
                let command = queue.command_buffer().expect("command");
                let mut blit = command.blit_command_encoder().expect("blit");
                blit.fill_buffer(&buffer, 0..65536, value).expect("fill");
                let at = TexturePlace::default();
                blit.copy_from_texture(&texture, at, [64, 4, 1], &output, at)
                    .expect("copy");
                blit.end_encoding();
                command.commit().expect("commit");
                finished(name, &command);
                assert_eq!(command.error(), None);
                let mut bytes = vec![0; 64 * 4 * 4];
                output
                    .image_bytes(
                        &mut bytes,
                        256,
                        Region {
                            origin: [0; 3],
                            size: [64, 4, 1],
                        },
                        0,
                        0,
                    )
                    .expect("read image");
                assert!(
                    bytes.iter().all(|byte| *byte == value),
                    "{name}: copied GPU texels"
                );
            }
            assert!(device.counters().metrics().over_copies_image_memory >= before + 2);
        });
    }

    /// Blocks may expose replay metadata only when the device enabled address capture.
    #[test]
    fn block_capture_metadata_matches_the_enabled_device_feature() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = device
                .take_block(crate::MemoryClass::Shared, 65536)
                .expect("a block");
            assert_eq!(
                block.capture_info().is_some(),
                device.buffer_device_address_capture_replay(),
                "{name}"
            );
            device.release_block(block).expect("release block");
        }
    }

    /// `Device::wait_idle` waits on the runtime's own completion: on an idle device it answers
    /// true at once; with a command buffer held on a shared event's value, false at its timeout,
    /// the command buffer still in flight; once the host sets the value, true with nothing in
    /// flight; after a quiesce, `Error::Quiesced`.
    #[test]
    fn every_device_waits_idle_until_its_held_command_buffer_retires() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let queue = device.new_command_queue(2).expect("a queue");
            let idle = |timeout: Duration| {
                (device.wait_idle(timeout)).unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            assert!(idle(PATIENCE), "{name}: a device with nothing committed");
            let release = device.new_shared_event().expect("an event");
            let held = queue.command_buffer().expect("a command buffer");
            (held.encode_wait_for_event(release.as_event(), 1)).expect("a wait");
            held.commit().expect("a commit");
            let started = Instant::now();
            assert!(
                !idle(Duration::from_millis(200)),
                "{name}: idle with a command buffer held on an event's value"
            );
            let waited = started.elapsed();
            assert!(
                waited >= Duration::from_millis(200) && core.pool.in_flight() == 1,
                "{name}: the wait answered after {waited:?}, {} in flight",
                core.pool.in_flight()
            );
            release.set_signaled_value(1);
            assert!(idle(PATIENCE), "{name}: the held command buffer released");
            assert_eq!(core.pool.in_flight(), 0, "{name}: in flight once idle");
            drop((held, queue, release));
            assert!(device.quiesce(PATIENCE), "{name}: a quiesce");
            match device.wait_idle(PATIENCE) {
                Err(Error::Quiesced) => {}
                other => panic!("{name}: a wait after a quiesce answered {other:?}"),
            }
            println!(
                "suspend: {name}: wait_idle false after {waited:?} while held, true once \
                 released, Quiesced after a quiesce"
            );
        }
    }

    /// An event's value restored on a new event is its value at once, a lower one changes
    /// nothing, a command buffer that waits for it goes at once, and one that then signals past
    /// it reaches its value: the semaphore, which counts GPU signals, is never signalled from the
    /// host, so the GPU's signal is its next count (the validation layer's log is empty, which a
    /// host signal to the Metal value breaks: `VUID-VkSubmitInfo2-semaphore-03882`).
    #[test]
    fn every_device_restores_an_event_s_value_below_its_next_gpu_signal() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(2).expect("a queue");
            let event = device.new_event().expect("an event");
            event.restore_signaled_value(10);
            assert_eq!(event.signaled_value(), 10, "{name}: the restored value");
            event.restore_signaled_value(4);
            assert_eq!(event.signaled_value(), 10, "{name}: a lower value restored");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(&event, 10)).expect("a wait");
            (command_buffer.encode_signal_event(&event, 11)).expect("a signal");
            command_buffer.commit().expect("a commit");
            (command_buffer.wait_until_completed()).expect("its completion");
            assert_eq!(
                event.signaled_value(),
                11,
                "{name}: the GPU's signal past it"
            );
            println!(
                "suspend: {name}: an event restored at 10 read 10, then 11 after a GPU \
                 signal"
            );
        }
    }
}
