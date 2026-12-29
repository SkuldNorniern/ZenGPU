//! Copies between devices, on both copy queues. A copy follows queued writes to the source and all
//! queued use of the destination, and later writes to either follow it.
//!
//! Devices with a direct link copy in one `hipMemcpyPeerAsync`. Others go through two pinned
//! slots: the source reads into one while the destination writes from the other, so the two links
//! work at the same time. On two RX 9060 XTs that is ~5.9 GB/s against ~3.1 GB/s in turns.

use std::sync::Arc;

use zengpu_hal::{BufferCopyOp, GpuDevice, Op, PeerCopyOp, Point, Queue, Result};

use crate::ffi::*;
use crate::{
    HIP_MEMCPY_D2H, HIP_MEMCPY_H2D, HipCore, HipDevice, Lane, OwnedEvent, Work, checked_range, lock,
};

pub(crate) const CHUNK: usize = 4 << 20;

impl HipCore {
    /// The event at this place of the side stream.
    fn side_event(&self) -> Result<Arc<OwnedEvent>> {
        let event = self.events.take(self)?;
        unsafe { self.check(hipEventRecord(event.raw, self.side), "hipEventRecord")? };
        Ok(event)
    }

    /// Last queued write to the buffer at `ptr`.
    fn last_write(&self, ptr: usize) -> Result<Option<Arc<OwnedEvent>>> {
        let lifetime = lock(&self.lifetime)?;
        let hazard = lifetime.hazards.get(&ptr);
        Ok(hazard
            .and_then(|hazard| hazard.last_write.as_ref())
            .map(|(_, event)| Arc::clone(event)))
    }
}

impl HipDevice {
    pub(crate) fn peer_copy(
        &self,
        src_device: &HipDevice,
        copy: PeerCopyOp,
        waits: &[Point],
    ) -> Result<Point> {
        let PeerCopyOp {
            dst,
            dst_offset,
            src,
            src_offset,
            len,
        } = copy;
        let (to, from) = (&self.core, &src_device.core);
        if Arc::ptr_eq(to, from) {
            let copy = Op::Copy(BufferCopyOp {
                src,
                src_offset,
                dst,
                dst_offset,
                len,
            });
            return to.submit(Queue::Copy, &[copy], waits);
        }
        let (dst_buf, src_buf) = (to.buffer(dst)?, from.buffer(src)?);
        let dst_at = checked_range(dst_offset, len, dst_buf.size, "peer copy destination")?;
        let src_at = checked_range(src_offset, len, src_buf.size, "peer copy source")?;
        if len == 0 {
            return to.submit(Queue::Copy, &[], waits);
        }
        let len = len as usize;
        to.reap(1)?;
        from.reap(1)?;
        let before = to.before(Queue::Copy, waits)?;
        let (from_ordinal, to_ordinal) = (from.info.ordinal, to.info.ordinal);
        let direct = u32::try_from(from_ordinal).is_ok_and(|peer| self.can_peer(peer));
        let lease = if direct {
            None
        } else {
            to.activate()?;
            Some(Arc::new(to.pinned.lease(len.min(2 * CHUNK))?))
        };

        // SAFETY: both ranges were checked above.
        let dst_ptr = unsafe { dst_buf.ptr.cast::<u8>().add(dst_at) };
        let src_ptr = unsafe { src_buf.ptr.cast::<u8>().add(src_at) };
        let whole = |to: &HipCore| unsafe {
            to.check(
                hipMemcpyPeerAsync(
                    dst_ptr.cast(),
                    to_ordinal,
                    src_ptr.cast(),
                    from_ordinal,
                    len,
                    to.side,
                ),
                "hipMemcpyPeerAsync",
            )
        };
        let staged = |host: *mut u8| {
            let mut written: [Option<Arc<OwnedEvent>>; 2] = [None, None];
            for (i, start) in (0..len).step_by(CHUNK).enumerate() {
                let slot = i % 2;
                let bytes = CHUNK.min(len - start);
                from.activate()?;
                if let Some(free) = written[slot].take() {
                    from.stream_wait(from.side, &free)?;
                }
                // SAFETY: the slot is inside the lease, and free once the stream gets here.
                let read = unsafe {
                    let host = host.add(slot * CHUNK);
                    from.check(
                        hipMemcpyAsync(
                            host.cast(),
                            src_ptr.add(start).cast(),
                            bytes,
                            src_buf.copy_kind(HIP_MEMCPY_D2H),
                            from.side,
                        ),
                        "hipMemcpyAsync peer D→H",
                    )?;
                    from.side_event()?
                };
                to.activate()?;
                to.stream_wait(to.side, &read)?;
                // SAFETY: as above; the slot holds the chunk once the stream gets here.
                unsafe {
                    let host = host.add(slot * CHUNK);
                    to.check(
                        hipMemcpyAsync(
                            dst_ptr.add(start).cast(),
                            host.cast(),
                            bytes,
                            dst_buf.copy_kind(HIP_MEMCPY_H2D),
                            to.side,
                        ),
                        "hipMemcpyAsync peer H→D",
                    )?;
                }
                written[slot] = Some(to.side_event()?);
            }
            Ok(())
        };

        // both held, so copies in opposite directions never wait for each other; one order for all
        let (first, second) = if to_ordinal < from_ordinal {
            (to, from)
        } else {
            (from, to)
        };
        let _first = lock(&first.queue)?;
        let _second = lock(&second.queue)?;
        let mut done = Point::DONE;
        let source = from.enqueue(Lane::Copy, &[(src_buf.ptr as usize, false)], |from| {
            let written = from.last_write(src_buf.ptr as usize)?;
            let copied = to.enqueue(Lane::Copy, &[(dst_buf.ptr as usize, true)], |to| {
                for event in before.iter().map(|work| &work.event).chain(&written) {
                    to.stream_wait(to.side, event)?;
                }
                match &lease {
                    Some(lease) => staged(lease.ptr()),
                    None => whole(to),
                }
            });
            let (serial, event) = match copied {
                Ok(copied) => copied,
                Err(error) => {
                    // the slots go back only after the reads into them
                    unsafe { hipStreamSynchronize(from.side) };
                    return Err(error);
                }
            };
            from.activate()?;
            // the source buffer lives until the copy is over
            let waited = from.stream_wait(from.side, &event);
            done = to.timeline.push(
                Queue::Copy,
                Work {
                    serial,
                    event,
                    _lease: lease.clone(),
                },
            );
            waited
        });
        let (serial, event) = source?;
        from.timeline.push(
            Queue::Copy,
            Work {
                serial,
                event,
                _lease: None,
            },
        );
        Ok(done)
    }
}
