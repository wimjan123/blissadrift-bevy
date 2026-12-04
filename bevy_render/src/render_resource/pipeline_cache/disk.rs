use bevy_log::{info, warn};
use std::{
    fs,
    hash::Hasher,
    io::ErrorKind,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub(super) struct DiskPipelineCache {
    cache: wgpu::PipelineCache,
    path: PathBuf,
    saved: Option<u64>,
    changed_at: Option<Instant>,
}

impl DiskPipelineCache {
    pub(super) fn load(device: &wgpu::Device) -> Option<Self> {
        let dir = std::env::var_os("BLISSADRIFT_WGPU_CACHE_DIR")?;
        if dir.is_empty() || !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        let key = wgpu::util::pipeline_cache_key(&device.adapter_info())?;
        let path = Path::new(&dir).join(key);
        let data = match fs::read(&path) {
            Ok(data) => Some(data),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => {
                warn!("Could not read the wgpu pipeline cache at {path:?}: {error}");
                None
            }
        };
        // SAFETY: this private directory is populated only with previous get_data results from this
        // application. wgpu checks adapter and format compatibility and starts empty on a mismatch.
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("BlissaDrift persistent Vulkan pipelines"),
                data: data.as_deref(),
                fallback: true,
            })
        };
        info!(
            "wgpu pipeline cache input: {} bytes",
            data.as_ref().map_or(0, Vec::len)
        );
        Some(Self {
            cache,
            path,
            saved: data.as_deref().map(fingerprint),
            changed_at: None,
        })
    }

    pub(super) fn handle(&self) -> wgpu::PipelineCache {
        self.cache.clone()
    }

    pub(super) fn changed(&mut self) {
        self.changed_at = Some(Instant::now());
    }

    pub(super) fn save_if_quiet(&mut self) {
        if self
            .changed_at
            .is_some_and(|at| at.elapsed() >= Duration::from_secs(2))
        {
            self.save();
        }
    }

    fn save(&mut self) {
        self.changed_at = None;
        let Some(data) = self.cache.get_data() else {
            return;
        };
        let saved = fingerprint(&data);
        if self.saved == Some(saved) {
            return;
        }
        let temporary = self
            .path
            .with_extension(format!("{}.tmp", std::process::id()));
        match fs::write(&temporary, &data).and_then(|()| fs::rename(&temporary, &self.path)) {
            Ok(()) => {
                self.saved = Some(saved);
                info!("wgpu pipeline cache saved: {} bytes", data.len());
            }
            Err(error) => {
                let _ = fs::remove_file(temporary);
                warn!(
                    "Could not save the wgpu pipeline cache at {:?}: {error}",
                    self.path
                );
            }
        }
    }
}

impl Drop for DiskPipelineCache {
    fn drop(&mut self) {
        if self.changed_at.is_some() {
            self.save();
        }
    }
}

fn fingerprint(data: &[u8]) -> u64 {
    let mut hasher = std::hash::DefaultHasher::new();
    hasher.write(data);
    hasher.finish()
}
