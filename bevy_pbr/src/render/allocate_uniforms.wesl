//! A compute shader that allocates `MeshUniform`s.
//!
//! This shader runs before mesh preprocessing in order to determine the
//! positions of `MeshUniform`s. Unlike `MeshInputUniform`s, which are scattered
//! throughout the buffer, `MeshUniform`s are indexed by instance ID, and so we
//! must place instances of the same mesh together in the buffer. One thread
//! corresponds to one bin (a.k.a. draw, a.k.a. batch), and every batch set
//! (i.e. multidraw operation) gets its own prefix sum.
//!
//! BlissaDrift: one dispatch per phase covers every batch set of one (view,
//! phase, mesh indexed-ness) combination. Each workgroup finds its batch set in
//! the `jobs` table. Upstream dispatched each phase once per batch set, and
//! wgpu puts a barrier between dispatches that write the same buffer, so
//! hundreds of tiny dispatches cost more than the work itself (#504, voorstel
//! 48).
//!
//! Essentially, the goal of this shader is to perform a prefix sum, using the
//! "scan-then-fan" approach. It has three phases:
//!
//! 1. *Local scan*: Perform a [Hillis-Steele scan] on each chunk of draws, where
//! the size of each chunk (i.e. the number of draws) is equal to the workgroup
//! size (256). Write the total size for this chunk to the fan buffer. One
//! workgroup per chunk of every batch set.
//!
//! 2. *Global scan*: Do a Hillis-Steele scan on the fan buffer of each batch
//! set. Now we know the running total for each chunk. One workgroup per batch
//! set.
//!
//! 3. *Fan*: Copy the running total for each chunk to every element of that
//! chunk. One workgroup per chunk of every batch set.
//!
//! Note that, for batch sets (i.e. multidraw indirect calls) that have fewer
//! than 256 batches in them, we only need step (1). This is the common case:
//! steps (2) and (3) only run when some batch set has more.
//!
//! [Hillis-Steele scan]: https://en.wikipedia.org/wiki/Prefix_sum#Algorithm_1:_Shorter_span,_more_parallel

import bevy_render::occlusion_culling::mesh_preprocess_types::{
    BinMetadata, IndirectParametersMetadata, SceneUnpackingJob, SceneUnpackingMetadata
};

/// The number of threads in a workgroup.
const WORKGROUP_SIZE: u32 = 256u;

/// The totals for this (view, phase, mesh indexed-ness) combination.
@group(0) @binding(0) var<uniform> scene_unpacking_metadata: SceneUnpackingMetadata;

/// Information for each bin, including the indirect parameters offset and the
/// instance count, for all batch sets, one batch set after the other.
@group(0) @binding(1) var<storage> bin_metadata: array<BinMetadata>;

/// The array of indirect parameters metadata that we fill out, one for each
/// batch.
@group(0) @binding(2) var<storage, read_write> indirect_parameters_metadata:
    array<IndirectParametersMetadata>;

/// A temporary buffer that stores the mesh uniform index of the last instance
/// plus one for each workgroup (i.e. for each 256-bin chunk), for all batch
/// sets, one batch set after the other.
///
/// This is accumulated in the second stage and written out in the third.
@group(0) @binding(3) var<storage, read_write> fan_buffer: array<u32>;

/// One entry per batch set: where its data starts in the arrays above and
/// where its output goes.
@group(0) @binding(4) var<storage> jobs: array<SceneUnpackingJob>;

/// Scratch memory that stores the prefix sum for every element in our chunk.
var<workgroup> output_offsets: array<u32, 256>;

/// The first chunk and the number of chunks of the batch set of a global scan
/// workgroup, shared so that its loop bounds are uniform.
var<workgroup> global_scan_chunk_start: u32;
var<workgroup> global_scan_chunk_count: u32;

/// Returns the index of the batch set that owns the given chunk: the last job
/// whose `chunk_start` is at most `chunk`.
fn find_job(chunk: u32) -> u32 {
    var lo = 0u;
    var hi = scene_unpacking_metadata.job_count;
    while (hi - lo > 1u) {
        let mid = (lo + hi) / 2u;
        if (jobs[mid].chunk_start <= chunk) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/// The index of this workgroup among all workgroups of the dispatch. More than
/// 65535 chunks or batch sets spread the workgroups over two dimensions, and
/// the workgroups beyond the count return right away.
fn flat_group(group_id: vec3<u32>, num_groups: vec3<u32>) -> u32 {
    return group_id.x + group_id.y * num_groups.x;
}

/// The first step of the prefix sum. This computes the prefix sum for each
/// 256-element chunk.
///
/// Note that this will be the *only* step in the operation if every batch set
/// has 256 or fewer bins. Thus we must fill in the indirect parameters metadata
/// for each batch here, as we can't guarantee that the following two steps
/// will be run at all.
@compute @workgroup_size(256, 1, 1)
fn allocate_local_scan(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(num_workgroups) num_groups: vec3<u32>
) {
    let group = flat_group(group_id, num_groups);
    if (group >= scene_unpacking_metadata.chunk_count) {
        return;
    }
    let job = jobs[find_job(group)];
    let chunk = group - job.chunk_start;

    let block_start = chunk * WORKGROUP_SIZE;
    let block_end = min(block_start + WORKGROUP_SIZE, job.bin_count);
    // The bin of this thread, relative to its batch set.
    let bin = block_start + local_id.x;

    // If this is the first chunk of the batch set, take the first output index
    // from the metadata into account. But if this is the second chunk or
    // beyond, don't do that, as the second and third phases will add it in and
    // we don't want to double-count it.
    if (chunk == 0u) {
        output_offsets[local_id.x] = job.first_output_mesh_uniform_index;
    } else {
        output_offsets[local_id.x] = 0u;
    }
    workgroupBarrier();

    // We're doing an inclusive sum, so put the instance count in the *next* bin.
    if (bin < block_end && local_id.x < WORKGROUP_SIZE - 1u) {
        output_offsets[local_id.x + 1] = bin_metadata[job.bin_metadata_start + bin].instance_count;
    }
    workgroupBarrier();

    // Prefix sum within our workgroup.
    hillis_steele_scan(local_id.x);

    // Now write the indirect parameters metadata for this batch. We fill in the
    // `base_output_index` with the value of the prefix sum (which might be
    // incomplete if this isn't the first chunk). We also populate a few
    // bookkeeping fields for later rendering passes to use.
    if (bin < block_end) {
        let indirect_parameters_offset =
            job.first_indirect_parameters_index +
            bin_metadata[job.bin_metadata_start + bin].indirect_parameters_offset;
        indirect_parameters_metadata[indirect_parameters_offset].base_output_index =
            output_offsets[local_id.x];
        indirect_parameters_metadata[indirect_parameters_offset].batch_set_index =
            job.batch_set_index;
        // These parameters get filled in later. Initialize them to zero for now.
        // This is required in the case of the early/late instance counts
        // because the mesh preprocessing shader will atomically increment them.
        indirect_parameters_metadata[indirect_parameters_offset].mesh_index = 0u;
        indirect_parameters_metadata[indirect_parameters_offset].early_instance_count = 0u;
        indirect_parameters_metadata[indirect_parameters_offset].late_instance_count = 0u;
    }

    // If this is the last element in the workgroup, put the total number of
    // instances (plus the first output mesh uniform index if we're the first
    // chunk) in the fan buffer in preparation for the next phase.
    if (local_id.x == WORKGROUP_SIZE - 1u) {
        var chunk_total = output_offsets[WORKGROUP_SIZE - 1u];
        if (bin < block_end) {
            chunk_total += bin_metadata[job.bin_metadata_start + bin].instance_count;
        }
        fan_buffer[group] = chunk_total;
    }
}

/// The second step of the prefix sum.
///
/// This step takes the intermediate fan values computed in the previous step
/// (i.e. the sum going out of each chunk) and performs one or more Hillis-Steele
/// scans in order to compute the fan value going into each chunk. One
/// workgroup handles one batch set.
///
/// This step is omitted if every batch set has 256 or fewer draws, and a batch
/// set with 256 or fewer draws returns right away.
@compute @workgroup_size(256, 1, 1)
fn allocate_global_scan(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(num_workgroups) num_groups: vec3<u32>
) {
    let group = flat_group(group_id, num_groups);
    if (group >= scene_unpacking_metadata.job_count) {
        return;
    }
    if (local_id.x == 0u) {
        let job = jobs[group];
        global_scan_chunk_start = job.chunk_start;
        global_scan_chunk_count = div_ceil(job.bin_count, WORKGROUP_SIZE);
    }
    let chunk_start = workgroupUniformLoad(&global_scan_chunk_start);
    let chunk_count = workgroupUniformLoad(&global_scan_chunk_count);
    if (chunk_count <= 1u) {
        return;
    }

    var sum = 0u;

    // Do a sequential loop over each block of 256 chunks. Because each
    // iteration of this loop covers 64K meshes, the fact that it's sequential
    // isn't going to be a problem in practice.
    for (var block_start = 0u; block_start < chunk_count; block_start += WORKGROUP_SIZE) {
        // Set up the Hillis-Steele scan.
        let block_end = min(block_start + WORKGROUP_SIZE, chunk_count);
        let global_id = block_start + local_id.x;
        if (global_id < block_end) {
            output_offsets[local_id.x] = fan_buffer[chunk_start + global_id];
        }
        workgroupBarrier();

        // Perform the scan.
        hillis_steele_scan(local_id.x);

        // Write the value back.
        // Note that we don't need a workgroup barrier here because
        // `hillis_steele_scan` already did one.
        if (global_id < block_end) {
            fan_buffer[chunk_start + global_id] = sum + output_offsets[local_id.x];
        }

        // Save the sum coming out of this block for the next one.
        sum += output_offsets[WORKGROUP_SIZE - 1u];
        workgroupBarrier();
    }
}

/// The third step of the prefix sum.
///
/// We take the summed fan value computed in the previous step and add it in to
/// each value of each chunk beyond the first of its batch set. The first chunk
/// of each batch set has nothing to do.
///
/// This step is omitted if every batch set has 256 or fewer draws.
@compute @workgroup_size(256, 1, 1)
fn allocate_fan(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(num_workgroups) num_groups: vec3<u32>
) {
    let group = flat_group(group_id, num_groups);
    if (group >= scene_unpacking_metadata.chunk_count) {
        return;
    }
    let job = jobs[find_job(group)];
    let chunk = group - job.chunk_start;
    if (chunk == 0u) {
        return;
    }
    let bin = chunk * WORKGROUP_SIZE + local_id.x;
    if (bin >= job.bin_count) {
        return;
    }

    // The running total going out of the previous chunk of this batch set.
    let fan_value = fan_buffer[group - 1u];
    let indirect_parameters_offset =
        job.first_indirect_parameters_index +
        bin_metadata[job.bin_metadata_start + bin].indirect_parameters_offset;
    indirect_parameters_metadata[indirect_parameters_offset].base_output_index += fan_value;
}

/// Calculates a running exclusive sum.
/// https://en.wikipedia.org/wiki/Prefix_sum#Algorithm_1:_Shorter_span,_more_parallel
fn hillis_steele_scan(local_id: u32) {
    for (var offset = 1u; offset < WORKGROUP_SIZE; offset *= 2u) {
        var term = 0u;
        if (local_id >= offset) {
            term = output_offsets[local_id - offset];
        }
        workgroupBarrier();
        output_offsets[local_id] += term;
        workgroupBarrier();
    }
}

/// Divides unsigned integer a by b, rounding up.
fn div_ceil(a: u32, b: u32) -> u32 {
    return (a + b - 1u) / b;
}
