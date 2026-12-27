//! Which submissions are still running, and what waits for them before it can be freed.

use std::collections::VecDeque;

/// Open submissions of a device and the resources they may still use. For backends, next to
/// [`SlotMap::retire`](crate::SlotMap::retire).
///
/// A resource waits only for submissions that were open when it was destroyed. Later ones can't
/// name it, so a device that always has work queued still frees memory.
#[derive(Debug)]
pub struct InFlight<T> {
    last: u64,
    /// Open serials, ascending.
    open: VecDeque<u64>,
    /// Resources with the last serial that may use them, ascending.
    waiting: VecDeque<(u64, T)>,
}

impl<T> Default for InFlight<T> {
    fn default() -> Self {
        Self {
            last: 0,
            open: VecDeque::new(),
            waiting: VecDeque::new(),
        }
    }
}

impl<T> InFlight<T> {
    /// Opens a submission. Call it before the submission looks up any handle, and pass the serial
    /// to [`Self::finish`] once.
    pub fn begin(&mut self) -> u64 {
        self.last += 1;
        self.open.push_back(self.last);
        self.last
    }

    pub fn is_idle(&self) -> bool {
        self.open.is_empty()
    }

    /// Holds `resource` until every submission open now has finished. While idle nothing would
    /// give it back, so free it at once instead.
    pub fn defer(&mut self, resource: T) {
        self.waiting.push_back((self.last, resource));
    }

    /// Closes a submission and returns what no open submission can use any more, in the order it
    /// was deferred.
    #[must_use = "the returned resources are to be freed"]
    pub fn finish(&mut self, serial: u64) -> Vec<T> {
        if self.open.front() == Some(&serial) {
            self.open.pop_front();
        } else if let Ok(at) = self.open.binary_search(&serial) {
            self.open.remove(at);
        }
        let oldest = self.open.front().copied().unwrap_or(u64::MAX);
        let ready = self.waiting.partition_point(|&(last, _)| last < oldest);
        self.waiting.drain(..ready).map(|(_, r)| r).collect()
    }

    /// Everything still waiting, for a device that has already stopped its work.
    pub fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        self.waiting.drain(..).map(|(_, resource)| resource)
    }
}

#[cfg(test)]
mod tests {
    use super::InFlight;

    #[test]
    fn resource_waits_for_the_submissions_open_at_its_destruction_only() {
        let mut work = InFlight::default();
        let first = work.begin();
        let second = work.begin();
        work.defer("a");
        let third = work.begin();
        work.defer("b");
        // out of order: `first` may still use both
        assert!(work.finish(second).is_empty());
        assert_eq!(work.finish(first), ["a"]);
        assert!(!work.is_idle());
        assert_eq!(work.finish(third), ["b"]);
        assert!(work.is_idle());
    }

    #[test]
    fn overlapping_submissions_never_hold_a_resource_forever() {
        let mut work = InFlight::default();
        let mut previous = work.begin();
        for round in 0..100 {
            work.defer(round);
            let next = work.begin();
            assert_eq!(work.finish(previous), [round]);
            previous = next;
        }
    }
}
