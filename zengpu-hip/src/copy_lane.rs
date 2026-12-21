//! Copies on a stream of their own, beside compute. A cross-device copy is ordered against both
//! devices' queued work by buffer hazards: it follows writes to the source and the destination,
//! and later writes to either follow it. Tickets let compute wait for it on the GPU.
//!
//! Devices with a direct peer link copy in one `hipMemcpyPeerAsync`. Others stage through a
//! pinned block: the source stream reads chunks into it and the destination stream writes each
//! chunk once its read has finished, so the two links work at the same time.

use std::slice::from_ref;
use std::sync::Arc;
use std::time::Duration;

use zengpu_hal::{
    BufferCopyOp, CompletedSubmission, ComputeOp, GpuDevice, GpuSubmission, PeerCopyOp,
    QueueTicket, Result, Submission,
};

use crate::ffi::*;
use crate::{
    HIP_MEMCPY_D2H, HIP_MEMCPY_H2D, HipCore, HipDevice, Lane, OwnedEvent, checked_range, lock, peer,
};

impl HipCore {
    /// Events of work still queued that writes `ptr`.
    fn pending_writes(&self, ptr: usize) -> Result<Vec<Arc<OwnedEvent>>> {
        let lifetime = lock(&self.lifetime)?;
        Ok(lifetime
            .hazards
            .get(&ptr)
            .and_then(|hazard| hazard.last_write.as_ref())
            .map(|(_, event)| Arc::clone(event))
            .into_iter()
            .collect())
    }

    fn wait_events(&self, events: &[Arc<OwnedEvent>]) -> Result<()> {
        for event in events {
            unsafe {
                self.check(
                    hipStreamWaitEvent(self.copy, event.raw, 0),
                    "hipStreamWaitEvent",
                )?
            };
        }
        Ok(())
    }
}

impl HipDevice {
    pub(crate) fn ticket_for(
        &self,
        submission: Submission,
        event: Option<Arc<OwnedEvent>>,
    ) -> Result<(Submission, QueueTicket)> {
        let ticket = match event {
            Some(event) => self.core.issue_ticket(event)?,
            None => QueueTicket::COMPLETE,
        };
        Ok((submission, ticket))
    }

    pub(crate) fn peer_copy_async(
        &self,
        cycle_id: u64,
        src_device: &HipDevice,
        copy: PeerCopyOp,
        waits: &[QueueTicket],
    ) -> Result<(Submission, Option<Arc<OwnedEvent>>)> {
        let PeerCopyOp {
            dst,
            dst_offset,
            src,
            src_offset,
            len: bytes,
        } = copy;
        let (dst_core, src_core) = (&self.core, &src_device.core);
        let dst_buf = dst_core.buffer(dst)?;
        let src_buf = src_core.buffer(src)?;
        let dst_at = checked_range(dst_offset, bytes, dst_buf.size, "peer copy destination")?;
        let src_at = checked_range(src_offset, bytes, src_buf.size, "peer copy source")?;
        if Arc::ptr_eq(dst_core, src_core) {
            let copy = ComputeOp::CopyBuffer(BufferCopyOp {
                src,
                src_offset,
                dst,
                dst_offset,
                len: bytes,
            });
            return self.submit_compute_on(Lane::Copy, cycle_id, &[copy], waits);
        }
        if bytes == 0 && waits.is_empty() {
            return Ok((Box::new(CompletedSubmission::new(cycle_id)), None));
        }
        let bytes = bytes as usize;
        let wait_events = dst_core.resolve_tickets(waits)?;
        let (src_ptr, dst_ptr) = (src_buf.ptr as usize, dst_buf.ptr as usize);
        let (src_ordinal, dst_ordinal) = (src_core.info.ordinal, dst_core.info.ordinal);

        let sub = if u32::try_from(src_ordinal).is_ok_and(|peer| self.can_peer(peer)) {
            let src_events = src_core.pending_writes(src_ptr)?;
            let sub = dst_core.record(cycle_id, Lane::Copy, None, &[(dst_ptr, true)], |core| {
                core.wait_events(&wait_events)?;
                core.wait_events(&src_events)?;
                unsafe {
                    core.check(
                        hipMemcpyPeerAsync(
                            dst_buf.ptr.cast::<u8>().add(dst_at).cast(),
                            dst_ordinal,
                            src_buf.ptr.cast::<u8>().add(src_at).cast(),
                            src_ordinal,
                            bytes,
                            core.copy,
                        ),
                        "hipMemcpyPeerAsync",
                    )
                }
            })?;
            let done = lock(&sub.event)?.clone();
            if let Some(done) = done {
                let source =
                    src_core.record(cycle_id, Lane::Copy, None, &[(src_ptr, false)], |core| {
                        core.wait_events(&[done])
                    })?;
                lock(&sub.peers)?.push(source);
            }
            sub
        } else {
            dst_core.activate()?;
            let lease = dst_core.pinned.lease(bytes)?;
            let host = lease.ptr();
            let mut reads = Vec::new();
            let source =
                src_core.record(cycle_id, Lane::Copy, None, &[(src_ptr, false)], |core| {
                    for start in (0..bytes).step_by(peer::CHUNK) {
                        let len = peer::CHUNK.min(bytes - start);
                        unsafe {
                            core.check(
                                hipMemcpyAsync(
                                    host.add(start).cast(),
                                    (src_buf.ptr as *const u8).add(src_at + start).cast(),
                                    len,
                                    src_buf.copy_kind(HIP_MEMCPY_D2H),
                                    core.copy,
                                ),
                                "hipMemcpyAsync peer D→H",
                            )?;
                        }
                        let event = core.events.take(core)?;
                        unsafe {
                            core.check(hipEventRecord(event.raw, core.copy), "hipEventRecord")?
                        };
                        reads.push(event);
                    }
                    Ok(())
                })?;
            let written = dst_core.record(cycle_id, Lane::Copy, None, &[(dst_ptr, true)], |core| {
                core.wait_events(&wait_events)?;
                for (read, start) in reads.iter().zip((0..bytes).step_by(peer::CHUNK)) {
                    let len = peer::CHUNK.min(bytes - start);
                    core.wait_events(from_ref(read))?;
                    unsafe {
                        core.check(
                            hipMemcpyAsync(
                                (dst_buf.ptr as *mut u8).add(dst_at + start).cast(),
                                host.add(start).cast(),
                                len,
                                dst_buf.copy_kind(HIP_MEMCPY_H2D),
                                core.copy,
                            ),
                            "hipMemcpyAsync peer H→D",
                        )?;
                    }
                }
                Ok(())
            });
            let mut sub = match written {
                Ok(sub) => sub,
                Err(error) => {
                    let _ = source.wait(Duration::MAX);
                    return Err(error);
                }
            };
            sub.lease = Some(lease);
            lock(&sub.peers)?.push(source);
            sub
        };
        let event = lock(&sub.event)?.clone();
        Ok((Box::new(sub), event))
    }
}
