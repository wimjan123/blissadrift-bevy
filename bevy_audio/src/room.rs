// BlissaDrift: the reverb of the room the listener is in, on everything the game plays. Voices are the main sound in
// an enclosed room and play without a place, so the room has to be on the bus, not baked into each file.
//! A room reverb on the whole output: a feedback delay network per room, so a game can let a cellar and a corridor
//! ring each in their own way and crossfade between them as the listener walks through.

use alloc::sync::Arc;
use bevy_ecs::prelude::Resource;
use core::time::Duration;
use rodio::{source::SeekError, ChannelCount, Sample, SampleRate, Source};
use std::sync::Mutex;

/// How many rooms can ring at the same time.
pub const ROOMS: usize = 2;

/// How a room rings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Room {
    /// Linear gain of the reverb, added to the dry sound. Zero switches the room off once its tail has died.
    pub wet: f32,
    /// Seconds for the reverb to fall by 60 dB at low and middle frequencies (RT60).
    pub decay: f32,
    /// RT60 at the top of the spectrum: shorter than `decay` in a room that swallows highs.
    pub high_decay: f32,
    /// Seconds before the reverb starts: about the time to the first walls.
    pub pre_delay: f32,
    /// Scales the delay lines: 1.0 for a room with a mean free path of some three metres. Takes effect only while the
    /// room is silent.
    pub size: f32,
}

impl Room {
    /// No reverb.
    pub const DRY: Self = Self { wet: 0.0, decay: 0.5, high_decay: 0.3, pre_delay: 0.005, size: 1.0 };
}

impl Default for Room {
    fn default() -> Self {
        Self::DRY
    }
}

/// The rooms the game wants to hear. Set them every frame or when the listener moves; the audio thread follows with a
/// short glide.
#[derive(Resource, Clone, Default)]
pub struct RoomAcoustics(Arc<Mutex<[Room; ROOMS]>>);

impl RoomAcoustics {
    /// Sets room `slot` (below [`ROOMS`]).
    pub fn set(&self, slot: usize, room: Room) {
        if let Ok(mut rooms) = self.0.lock() {
            rooms[slot] = room;
        }
    }

    /// Sets every room at once, so the audio thread never hears one room of a new pair with one of the old.
    pub fn set_all(&self, rooms: [Room; ROOMS]) {
        if let Ok(mut held) = self.0.lock() {
            *held = rooms;
        }
    }

    /// The rooms as last set.
    pub fn rooms(&self) -> [Room; ROOMS] {
        self.0.lock().map(|rooms| *rooms).unwrap_or([Room::DRY; ROOMS])
    }
}

const LINES: usize = 8;
/// Delay lines in milliseconds at size 1: spread and without common factors, so the echoes do not pile up.
const LINE_MS: [f32; LINES] = [17.3, 19.7, 23.1, 26.9, 29.3, 33.7, 37.9, 41.3];
/// Series all-passes that smear each input into a dense first burst.
const DIFFUSER_MS: [f32; 4] = [4.7, 3.6, 12.7, 9.3];
const DIFFUSION: f32 = 0.62;
const LONGEST_PRE_DELAY: f32 = 0.05;
const LARGEST_SIZE: f32 = 2.0;
/// Seconds over which `wet` and the decay glide to a new value.
const GLIDE: f32 = 0.08;
/// Where the reverb has fallen to its `high_decay`.
const HIGH_HZ: f32 = 4000.0;

struct Delay {
    buffer: Vec<f32>,
    at: usize,
    length: usize,
}

impl Delay {
    fn new(longest: usize) -> Self {
        Self { buffer: alloc::vec![0.0; longest.max(1)], at: 0, length: longest.max(1) }
    }

    fn set_length(&mut self, length: usize) {
        self.length = length.clamp(1, self.buffer.len());
    }

    fn read(&self) -> f32 {
        let len = self.buffer.len();
        self.buffer[(self.at + len - self.length) % len]
    }

    fn write(&mut self, value: f32) {
        self.buffer[self.at] = value;
        self.at = (self.at + 1) % self.buffer.len();
    }

    fn clear(&mut self) {
        self.buffer.fill(0.0);
    }
}

/// One room's reverb on a mono input, with a stereo output. Public so a game can measure what a [`Room`] does offline.
pub struct Reverb {
    rate: f32,
    room: Room,
    target: Room,
    pre: Delay,
    diffusers: [Delay; 4],
    lines: [Delay; LINES],
    /// One-pole low-pass state and coefficients per line: the loop gain for `decay` at DC, for `high_decay` at
    /// [`HIGH_HZ`].
    damp: [f32; LINES],
    feedback: [(f32, f32); LINES],
    /// Mean square of the output, to know when the tail has died.
    energy: f32,
    idle: bool,
}

impl Reverb {
    /// A silent, dry reverb at `rate` samples per second.
    pub fn new(rate: u32) -> Self {
        let rate = rate as f32;
        let samples = |ms: f32| (ms * 0.001 * LARGEST_SIZE * rate).ceil() as usize + 1;
        let mut reverb = Self {
            rate,
            room: Room::DRY,
            target: Room::DRY,
            pre: Delay::new((LONGEST_PRE_DELAY * rate) as usize + 1),
            diffusers: DIFFUSER_MS.map(|ms| Delay::new(samples(ms))),
            lines: LINE_MS.map(|ms| Delay::new(samples(ms))),
            damp: [0.0; LINES],
            feedback: [(0.0, 0.0); LINES],
            energy: 0.0,
            idle: true,
        };
        reverb.resize();
        reverb.tune();
        reverb
    }

    /// Moves towards `room`: at once while silent, with a glide while it rings.
    pub fn set(&mut self, room: Room) {
        self.target = room;
        if self.idle {
            self.room = Room { wet: self.room.wet, ..room };
            self.resize();
            self.tune();
        }
    }

    fn resize(&mut self) {
        let size = self.room.size.clamp(0.25, LARGEST_SIZE);
        let samples = |ms: f32| (ms * 0.001 * size * self.rate).round() as usize;
        for (delay, ms) in self.lines.iter_mut().zip(LINE_MS) {
            delay.set_length(samples(ms));
        }
        for (delay, ms) in self.diffusers.iter_mut().zip(DIFFUSER_MS) {
            delay.set_length(samples(ms));
        }
        self.pre.set_length((self.room.pre_delay.clamp(0.0, LONGEST_PRE_DELAY) * self.rate) as usize);
    }

    /// Feedback gains for the decay: each line loses 60 dB over the RT60, at low frequencies `decay` and from
    /// [`HIGH_HZ`] up `high_decay`, through a one-pole low-pass in the loop.
    fn tune(&mut self) {
        let decay = self.room.decay.max(0.05);
        let high = self.room.high_decay.clamp(0.05, decay);
        let cos = (core::f32::consts::TAU * HIGH_HZ / self.rate).cos();
        for (line, feedback) in self.lines.iter().zip(&mut self.feedback) {
            let seconds = line.length as f32 / self.rate;
            let low = 10f32.powf(-3.0 * seconds / decay);
            let top = 10f32.powf(-3.0 * seconds / high);
            // |b / (1 - a e^-jw)| is `low` at DC and `top` at HIGH_HZ: a root of a quadratic in the pole a.
            let (a2, a1) = (low * low - top * top, 2.0 * (top * top * cos - low * low));
            let pole = if a2 < 1e-9 { 0.0 } else { (-a1 - (a1 * a1 - 4.0 * a2 * a2).max(0.0).sqrt()) / (2.0 * a2) };
            *feedback = (low * (1.0 - pole), pole);
        }
    }

    /// Whether the reverb is off and its tail has died.
    pub fn idle(&self) -> bool {
        self.idle
    }

    /// One sample in, the reverb's stereo sample out (without the dry sound).
    pub fn process(&mut self, input: f32) -> (f32, f32) {
        if self.idle {
            if self.target.wet <= 1e-5 {
                return (0.0, 0.0);
            }
            self.idle = false;
        }
        let glide = 1.0 - (-1.0 / (GLIDE * self.rate)).exp();
        let was = self.room;
        self.room.wet += (self.target.wet - self.room.wet) * glide;
        self.room.decay += (self.target.decay - self.room.decay) * glide;
        self.room.high_decay += (self.target.high_decay - self.room.high_decay) * glide;
        if (self.room.decay - was.decay).abs() > 1e-4 || (self.room.high_decay - was.high_decay).abs() > 1e-4 {
            self.tune();
        }

        self.pre.write(input);
        let mut x = self.pre.read();
        for diffuser in &mut self.diffusers {
            let delayed = diffuser.read();
            let v = x + DIFFUSION * delayed;
            diffuser.write(v);
            x = delayed - DIFFUSION * v;
        }

        let mut out = [0.0f32; LINES];
        for ((line, damp), &(gain, pole)) in self.lines.iter().zip(&mut self.damp).zip(&self.feedback) {
            let read = line.read();
            *damp = gain * read + pole * *damp;
        }
        out.copy_from_slice(&self.damp);
        hadamard(&mut out);
        let scale = 1.0 / (LINES as f32).sqrt();
        for (i, line) in self.lines.iter_mut().enumerate() {
            line.write(out[i] * scale + x * if i % 2 == 0 { 0.5 } else { -0.5 });
        }
        let left = self.damp[0] - self.damp[1] + self.damp[2] - self.damp[3] + self.damp[4] - self.damp[5]
            + self.damp[6] - self.damp[7];
        let right = self.damp[0] + self.damp[1] - self.damp[2] - self.damp[3] + self.damp[4] + self.damp[5]
            - self.damp[6] - self.damp[7];
        let wet = self.room.wet * 0.5;
        let (left, right) = (left * wet, right * wet);
        self.energy += (left * left + right * right - self.energy) * (1.0 / self.rate);
        if self.target.wet <= 1e-5 && self.room.wet < 1e-4 && self.energy < 1e-10 {
            self.go_idle();
        }
        (left, right)
    }

    fn go_idle(&mut self) {
        self.idle = true;
        self.room.wet = 0.0;
        self.energy = 0.0;
        self.damp = [0.0; LINES];
        self.pre.clear();
        for delay in self.diffusers.iter_mut().chain(&mut self.lines) {
            delay.clear();
        }
        let target = self.target;
        self.set(target);
    }
}

/// In-place fast Walsh-Hadamard transform: the lossless mixing matrix between the lines (without its scale).
fn hadamard(values: &mut [f32; LINES]) {
    let mut half = 1;
    while half < LINES {
        for start in (0..LINES).step_by(half * 2) {
            for i in start..start + half {
                let (a, b) = (values[i], values[i + half]);
                values[i] = a + b;
                values[i + half] = a - b;
            }
        }
        half *= 2;
    }
}

/// Every sound of the game, dry, plus the rooms of [`RoomAcoustics`]. The rooms ring on mono and stereo, and on the
/// front left and right of a wider output; centre, subwoofer and surround channels pass dry, so a centre speaker or
/// subwoofer does not boom with the tail and silent surround channels do not thin the reverb's input.
pub(crate) struct RoomBus<S> {
    input: S,
    rooms: RoomAcoustics,
    /// The rooms as the reverbs were last set, so they are tuned again only when the game changed them.
    heard: [Room; ROOMS],
    reverbs: [Reverb; ROOMS],
    channels: usize,
    frame: Vec<f32>,
    at: usize,
    until_check: usize,
}

impl<S: Source> RoomBus<S> {
    pub(crate) fn new(input: S, rooms: RoomAcoustics) -> Self {
        let channels = input.channels().get() as usize;
        let rate = input.sample_rate().get();
        Self {
            input,
            rooms,
            heard: [Room::DRY; ROOMS],
            reverbs: core::array::from_fn(|_| Reverb::new(rate)),
            channels,
            frame: alloc::vec![0.0; channels],
            at: channels,
            until_check: 0,
        }
    }

    fn next_frame(&mut self) -> Option<()> {
        if self.until_check == 0 {
            self.until_check = 256;
            // Copy both rooms in one go and let go of the lock before any tuning, so the game thread never waits on
            // the audio thread.
            let rooms = self.rooms.0.try_lock().map(|rooms| *rooms).ok();
            if let Some(rooms) = rooms.filter(|rooms| *rooms != self.heard) {
                self.heard = rooms;
                for (reverb, room) in self.reverbs.iter_mut().zip(rooms) {
                    reverb.set(room);
                }
            }
        }
        self.until_check -= 1;
        for sample in &mut self.frame {
            *sample = self.input.next()? as f32;
        }
        let ringing = self.channels.min(2);
        let mono = self.frame[..ringing].iter().sum::<f32>() / ringing as f32;
        let (mut left, mut right) = (0.0, 0.0);
        for reverb in &mut self.reverbs {
            let (l, r) = reverb.process(mono);
            left += l;
            right += r;
        }
        if ringing == 1 {
            self.frame[0] += (left + right) * 0.5;
        } else {
            self.frame[0] += left;
            self.frame[1] += right;
        }
        self.at = 0;
        Some(())
    }
}

impl<S: Source> Iterator for RoomBus<S> {
    type Item = Sample;

    fn next(&mut self) -> Option<Sample> {
        if self.at >= self.channels {
            self.next_frame()?;
        }
        let sample = self.frame[self.at];
        self.at += 1;
        Some(sample as Sample)
    }
}

impl<S: Source> Source for RoomBus<S> {
    fn current_span_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> ChannelCount {
        self.input.channels()
    }

    fn sample_rate(&self) -> SampleRate {
        self.input.sample_rate()
    }

    fn total_duration(&self) -> Option<Duration> {
        None
    }

    fn try_seek(&mut self, _: Duration) -> Result<(), SeekError> {
        Err(SeekError::NotSupported { underlying_source: core::any::type_name::<Self>() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::num::NonZero;
    use rodio::buffer::SamplesBuffer;

    fn bus(channels: u16, samples: &[f32], rooms: RoomAcoustics) -> Vec<f32> {
        let input = SamplesBuffer::new(NonZero::new(channels).unwrap(), NonZero::new(48_000).unwrap(), samples.to_vec());
        RoomBus::new(input, rooms).collect()
    }

    fn signal(frames: usize, channels: usize) -> Vec<f32> {
        (0..frames * channels).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect()
    }

    #[test]
    fn a_dry_bus_passes_every_sample_unchanged() {
        for channels in [1, 2, 6] {
            let samples = signal(4800, channels);
            assert_eq!(bus(channels as u16, &samples, RoomAcoustics::default()), samples, "{channels} channels");
        }
    }

    #[test]
    fn on_a_wide_output_only_front_left_and_right_ring() {
        let rooms = RoomAcoustics::default();
        rooms.set(0, Room { wet: 0.5, decay: 1.5, high_decay: 1.0, pre_delay: 0.005, size: 1.0 });
        let samples = signal(9600, 6);
        let out = bus(6, &samples, rooms);
        assert_eq!(out.len(), samples.len());
        let changed = |channel: usize| out.iter().zip(&samples).skip(channel).step_by(6).any(|(o, s)| o != s);
        assert!(changed(0) && changed(1), "front left and right carry the room");
        assert!((2..6).all(|channel| !changed(channel)), "centre, subwoofer and surround stay dry");
    }

    #[test]
    fn a_sound_on_only_the_other_channels_of_a_wide_output_rings_nowhere() {
        let rooms = RoomAcoustics::default();
        rooms.set(0, Room { wet: 0.5, decay: 1.5, high_decay: 1.0, pre_delay: 0.005, size: 1.0 });
        let mut samples = signal(9600, 6);
        samples.chunks_mut(6).for_each(|frame| frame[..2].fill(0.0));
        assert_eq!(bus(6, &samples, rooms), samples, "centre, subwoofer and surround feed no room");
    }
}
