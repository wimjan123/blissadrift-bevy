//! An in-process output for recordings. The game pulls samples from the same spatial mixer and room bus
//! used by the device output, at the beginning of each recorded frame's audio interval.

use crate::{
    AudioPlayer, AudioSink, AudioSource, Pitch, PlaybackMode, PlaybackSettings, SpatialAudioSink,
    audio_output::{AudioOutput, PlaybackRemoveMarker},
    room::{RoomAcoustics, RoomBus},
};
use bevy_ecs::prelude::*;
use bevy_math::Vec3;
use core::{
    num::NonZero,
    sync::atomic::{AtomicU32, Ordering},
    time::Duration,
};
use rodio::{
    ChannelCount, Sample, SampleRate, Source,
    mixer::{Mixer, MixerSource, mixer},
    source::Zero,
};
use std::sync::Arc;

/// Sample rate of the stereo recording output.
pub const FRAME_AUDIO_RATE: u32 = 48_000;
const RATE: SampleRate = NonZero::new(FRAME_AUDIO_RATE).unwrap();
const STEREO: ChannelCount = NonZero::new(2).unwrap();

/// Mixed stereo samples and the active asset sources that contributed to them.
pub struct MixedAudio {
    /// Interleaved left and right samples.
    pub samples: Vec<Sample>,
    /// Levels before room reverb.
    pub sounds: Vec<SoundActivity>,
}

/// One asset player's level in the recorded frame.
pub struct SoundActivity {
    /// Entity owning the player.
    pub entity: Entity,
    /// Asset path.
    pub path: String,
    /// Initial position of a spatial emitter.
    pub position: Option<Vec3>,
    /// Peak amplitude during the frame.
    pub peak: f32,
}

pub(crate) struct AudioProbe {
    pub entity: Entity,
    pub path: String,
    pub position: Option<Vec3>,
}

pub(crate) struct FrameAudio {
    output: RoomBus<MixerSource>,
    meters: Vec<(AudioProbe, Arc<AtomicU32>)>,
}

impl FrameAudio {
    pub(crate) fn new(rooms: RoomAcoustics) -> (Mixer, Self) {
        let (bus, source) = mixer(STEREO, RATE);
        bus.add(Zero::new(STEREO, RATE));
        (
            bus,
            Self {
                output: RoomBus::new(source, rooms),
                meters: Vec::new(),
            },
        )
    }

    pub(crate) fn track(&mut self, bus: &Mixer, probe: AudioProbe) -> Mixer {
        let (player, source) = mixer(STEREO, RATE);
        let peak = Arc::new(AtomicU32::new(0));
        bus.add(Meter {
            source,
            peak: peak.clone(),
        });
        self.meters.push((probe, peak));
        player
    }
}

struct Meter {
    source: MixerSource,
    peak: Arc<AtomicU32>,
}

impl Iterator for Meter {
    type Item = Sample;

    fn next(&mut self) -> Option<Sample> {
        let sample = self.source.next()?;
        // IEEE positive floats have the same ordering as their bit patterns.
        self.peak
            .fetch_max(sample.abs().to_bits(), Ordering::Relaxed);
        Some(sample)
    }
}

impl Source for Meter {
    fn current_span_len(&self) -> Option<usize> {
        None
    }
    fn channels(&self) -> ChannelCount {
        STEREO
    }
    fn sample_rate(&self) -> SampleRate {
        RATE
    }
    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

#[derive(Resource)]
struct DeviceAudio(AudioOutput);

/// Routes audio into a fresh in-process mixer. Drop transient sounds and reverb from the
/// previous scene before jumping. Persistent players reconnect automatically.
pub fn reset_frame_audio(world: &mut World) -> bool {
    let Some(rooms) = world.get_resource::<RoomAcoustics>().cloned() else {
        return false;
    };
    clear_scene_sounds(world);
    if let Some(output) = world.remove_resource::<AudioOutput>() {
        world.insert_resource(DeviceAudio(output));
    }
    world.insert_resource(AudioOutput::for_frames(rooms));
    true
}

/// Returns to the original audio output after recording and drops any queued recording sounds.
pub fn restore_device_audio(world: &mut World) {
    if let Some(DeviceAudio(output)) = world.remove_resource::<DeviceAudio>() {
        clear_scene_sounds(world);
        world.insert_resource(output);
    }
}

fn clear_scene_sounds(world: &mut World) {
    let mut players = world.query::<(Entity, &PlaybackSettings)>();
    let players: Vec<_> = players
        .iter(world)
        .map(|(entity, settings)| (entity, settings.mode))
        .collect();
    for (entity, mode) in players {
        match mode {
            PlaybackMode::Despawn => {
                world.despawn(entity);
            }
            PlaybackMode::Once | PlaybackMode::Remove => {
                world.entity_mut(entity).remove::<(
                    AudioPlayer<AudioSource>,
                    AudioPlayer<Pitch>,
                    AudioSink,
                    SpatialAudioSink,
                    PlaybackSettings,
                    PlaybackRemoveMarker,
                )>();
            }
            PlaybackMode::Loop => {
                world
                    .entity_mut(entity)
                    .remove::<(AudioSink, SpatialAudioSink)>();
            }
        }
    }
}

/// Pulls `frames` stereo sample frames from the in-process mixer. Returns `None` with device audio.
pub fn mix_frame_audio(world: &mut World, frames: usize) -> Option<MixedAudio> {
    let mut audio = world.get_resource_mut::<AudioOutput>()?;
    let audio = audio.frames.as_mut()?.get_mut().unwrap();
    let samples = audio.output.by_ref().take(frames * 2).collect();
    let mut sounds = Vec::new();
    audio.meters.retain(|(probe, peak)| {
        let amplitude = f32::from_bits(peak.swap(0, Ordering::Relaxed));
        if amplitude > 0.0001 {
            sounds.push(SoundActivity {
                entity: probe.entity,
                path: probe.path.clone(),
                position: probe.position,
                peak: amplitude,
            });
        }
        Arc::strong_count(peak) > 1
    });
    Some(MixedAudio { samples, sounds })
}
