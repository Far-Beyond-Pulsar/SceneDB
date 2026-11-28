//! The implementation's side of every table.
use crate::lease::lease_drop;

pub(crate) static API: pulsar_scenedb::boundary::Api = pulsar_scenedb::boundary::Api {
    #[cfg(feature = "telemetry")]
    telemetry_logs: crate::telemetry::API_TELEMETRY_LOGS,
    lease_lease_drop: pulsar_scenedb::lease::LeaseDropFns { fwd_drop: lease_drop },
    archetype_archetypekey: crate::archetype::API_ARCHETYPE_ARCHETYPEKEY,
    archetype_archetype: crate::archetype::API_ARCHETYPE_ARCHETYPE,
    assets_assetid: crate::assets::API_ASSETS_ASSETID,
    assets_assettable_default: crate::assets::API_ASSETS_ASSETTABLE_DEFAULT,
    assets_world: crate::assets::API_ASSETS_WORLD,
    assets_free: crate::assets::API_ASSETS_FREE,
    cell_cellstorage: crate::cell::API_CELL_CELLSTORAGE,
    cell_type_celltype_debug: crate::cell_type::API_CELL_TYPE_CELLTYPE_DEBUG,
    cell_type_celltype: crate::cell_type::API_CELL_TYPE_CELLTYPE,
    cell_type_registeredcelltype_debug: crate::cell_type::API_CELL_TYPE_REGISTEREDCELLTYPE_DEBUG,
    cell_type_registeredcelltype: crate::cell_type::API_CELL_TYPE_REGISTEREDCELLTYPE,
    change_journal_componentchangekind: crate::change_journal::API_CHANGE_JOURNAL_COMPONENTCHANGEKIND,
    change_journal_changejournals_default: crate::change_journal::API_CHANGE_JOURNAL_CHANGEJOURNALS_DEFAULT,
    change_journal_free: crate::change_journal::API_CHANGE_JOURNAL_FREE,
    component_free: crate::component::API_COMPONENT_FREE,
        #[cfg(feature = "reflection")]
    component_methods_worldmethod_debug: crate::component_methods::API_COMPONENT_METHODS_WORLDMETHOD_DEBUG,
        #[cfg(feature = "reflection")]
    component_methods_componentmethod: crate::component_methods::API_COMPONENT_METHODS_COMPONENTMETHOD,
        #[cfg(feature = "reflection")]
    component_methods_componentcallerror_display: crate::component_methods::API_COMPONENT_METHODS_COMPONENTCALLERROR_DISPLAY,
        #[cfg(feature = "reflection")]
    component_methods_world: crate::component_methods::API_COMPONENT_METHODS_WORLD,
        #[cfg(feature = "reflection")]
    component_methods_free: crate::component_methods::API_COMPONENT_METHODS_FREE,
    component_ref_componentref: crate::component_ref::API_COMPONENT_REF_COMPONENTREF,
    derived_free: crate::derived::API_DERIVED_FREE,
    entity_entity: crate::entity::API_ENTITY_ENTITY,
    entity_entity_debug: crate::entity::API_ENTITY_ENTITY_DEBUG,
    #[cfg(feature = "reflection")]
    handle_handle_reflectable: crate::handle::API_HANDLE_HANDLE_REFLECTABLE,
    handle_handle_debug: crate::handle::API_HANDLE_HANDLE_DEBUG,
    handle_ledger_free: crate::handle_ledger::API_HANDLE_LEDGER_FREE,
    lease_leasemask: crate::lease::API_LEASE_LEASEMASK,
    lease_scratchpad: crate::lease::API_LEASE_SCRATCHPAD,
    liveness_livenessmask: crate::liveness::API_LIVENESS_LIVENESSMASK,
    mut_guard_muthooks: crate::mut_guard::API_MUT_GUARD_MUTHOOKS,
    mut_guard_mutdyn: crate::mut_guard::API_MUT_GUARD_MUTDYN,
    object_subscriptions_objectsubscriptions: crate::object_subscriptions::API_OBJECT_SUBSCRIPTIONS_OBJECTSUBSCRIPTIONS,
    object_subscriptions_free: crate::object_subscriptions::API_OBJECT_SUBSCRIPTIONS_FREE,
    page_pagelayout: crate::page::API_PAGE_PAGELAYOUT,
    page_page: crate::page::API_PAGE_PAGE,
    page_page2: crate::page::API_PAGE_PAGE2,
    page_page_drop: crate::page::API_PAGE_PAGE_DROP,
    registry_handleregistry: crate::registry::API_REGISTRY_HANDLEREGISTRY,
    relation_relationindex: crate::relation::API_RELATION_RELATIONINDEX,
    replication_replicationregistry: crate::replication::API_REPLICATION_REPLICATIONREGISTRY,
    replication_deltacompressor: crate::replication::API_REPLICATION_DELTACOMPRESSOR,
    replication_delta: crate::replication::API_REPLICATION_DELTA,
    replication_changetracker: crate::replication::API_REPLICATION_CHANGETRACKER,
    replication_sharedchangetracker: crate::replication::API_REPLICATION_SHAREDCHANGETRACKER,
    replication_entitycellmap: crate::replication::API_REPLICATION_ENTITYCELLMAP,
    replication_relevanceset: crate::replication::API_REPLICATION_RELEVANCESET,
    replication_authoritytable: crate::replication::API_REPLICATION_AUTHORITYTABLE,
    replication_snapshot: crate::replication::API_REPLICATION_SNAPSHOT,
    replication_reconciler: crate::replication::API_REPLICATION_RECONCILER,
    replication_unsafe: crate::replication::API_REPLICATION_UNSAFE,
    replication_free: crate::replication::API_REPLICATION_FREE,
    residency_state_default: crate::residency::API_RESIDENCY_STATE_DEFAULT,
    residency_state: crate::residency::API_RESIDENCY_STATE,
    residency_free: crate::residency::API_RESIDENCY_FREE,
    runtime_attacherror_display: crate::runtime::API_RUNTIME_ATTACHERROR_DISPLAY,
    runtime_unsafe: crate::runtime::API_RUNTIME_UNSAFE,
    runtime_free: crate::runtime::API_RUNTIME_FREE,
        #[cfg(feature = "gpu")]
    scene_db_scenedb: crate::scene_db::API_SCENE_DB_SCENEDB,
    schedule_schedule: crate::schedule::API_SCHEDULE_SCHEDULE,
    snapshot_livenesssnapshot: crate::snapshot::API_SNAPSHOT_LIVENESSSNAPSHOT,
    snapshot_revocationflag: crate::snapshot::API_SNAPSHOT_REVOCATIONFLAG,
    spatial_spatialcell: crate::spatial::API_SPATIAL_SPATIALCELL,
        #[cfg(feature = "gpu")]
    subsystem_subsystemregistry: crate::subsystem::API_SUBSYSTEM_SUBSYSTEMREGISTRY,
        #[cfg(feature = "gpu")]
    subsystem_subsystemdispatcherror_display: crate::subsystem::API_SUBSYSTEM_SUBSYSTEMDISPATCHERROR_DISPLAY,
        #[cfg(feature = "telemetry")]
    telemetry_querylog: crate::telemetry::API_TELEMETRY_QUERYLOG,
        #[cfg(feature = "telemetry")]
    telemetry_telemetrysnapshot: crate::telemetry::API_TELEMETRY_TELEMETRYSNAPSHOT,
        #[cfg(feature = "telemetry")]
    telemetry_telemetryserver: crate::telemetry::API_TELEMETRY_TELEMETRYSERVER,
        #[cfg(feature = "telemetry")]
    telemetry_free: crate::telemetry::API_TELEMETRY_FREE,
    time_gametime: crate::time::API_TIME_GAMETIME,
    token_typetoken: crate::token::API_TOKEN_TYPETOKEN,
    world_world: crate::world::API_WORLD_WORLD,
    world_insertdynerror: crate::world::API_WORLD_INSERTDYNERROR,
    world_insertdynerror_display: crate::world::API_WORLD_INSERTDYNERROR_DISPLAY,
        #[cfg(feature = "telemetry")]
    world_telemetry_world: crate::world_telemetry::API_WORLD_TELEMETRY_WORLD,
        #[cfg(feature = "gpu")]
    gpu_assets_geometryarena: crate::gpu::assets::API_GPU_ASSETS_GEOMETRYARENA,
        #[cfg(feature = "gpu")]
    gpu_assets_meshregistry: crate::gpu::assets::API_GPU_ASSETS_MESHREGISTRY,
        #[cfg(feature = "gpu")]
    gpu_assets_clusterbuffer: crate::gpu::assets::API_GPU_ASSETS_CLUSTERBUFFER,
        #[cfg(feature = "gpu")]
    gpu_assets_meshletbuffer: crate::gpu::assets::API_GPU_ASSETS_MESHLETBUFFER,
        #[cfg(feature = "gpu")]
    gpu_assets_materialregistry: crate::gpu::assets::API_GPU_ASSETS_MATERIALREGISTRY,
        #[cfg(feature = "gpu")]
    gpu_assets_texturestore: crate::gpu::assets::API_GPU_ASSETS_TEXTURESTORE,
        #[cfg(feature = "gpu")]
    gpu_buffer_registry_bufferhandle: crate::gpu::buffer_registry::API_GPU_BUFFER_REGISTRY_BUFFERHANDLE,
        #[cfg(feature = "gpu")]
    gpu_buffer_registry_bufferregistrationerror_display: crate::gpu::buffer_registry::API_GPU_BUFFER_REGISTRY_BUFFERREGISTRATIONERROR_DISPLAY,
        #[cfg(feature = "gpu")]
    gpu_buffer_registry_gpubufferregistry: crate::gpu::buffer_registry::API_GPU_BUFFER_REGISTRY_GPUBUFFERREGISTRY,
        #[cfg(feature = "gpu")]
    gpu_context_enginegpucontext: crate::gpu::context::API_GPU_CONTEXT_ENGINEGPUCONTEXT,
        #[cfg(feature = "gpu")]
    gpu_dirty_dirtymask: crate::gpu::dirty::API_GPU_DIRTY_DIRTYMASK,
        #[cfg(feature = "gpu")]
    gpu_dynamic_buffer_capacityerror_display: crate::gpu::dynamic_buffer::API_GPU_DYNAMIC_BUFFER_CAPACITYERROR_DISPLAY,
        #[cfg(feature = "gpu")]
    gpu_dynamic_buffer_free: crate::gpu::dynamic_buffer::API_GPU_DYNAMIC_BUFFER_FREE,
        #[cfg(feature = "gpu")]
    gpu_freelist_rangelist: crate::gpu::freelist::API_GPU_FREELIST_RANGELIST,
        #[cfg(feature = "gpu")]
    gpu_generation_generationbuffer: crate::gpu::generation::API_GPU_GENERATION_GENERATIONBUFFER,
        #[cfg(feature = "gpu")]
    gpu_grid_domain: crate::gpu::grid::API_GPU_GRID_DOMAIN,
        #[cfg(feature = "gpu")]
    gpu_grid_streaminggrid: crate::gpu::grid::API_GPU_GRID_STREAMINGGRID,
        #[cfg(feature = "gpu")]
    gpu_grid_free: crate::gpu::grid::API_GPU_GRID_FREE,
        #[cfg(feature = "gpu")]
    gpu_harvest_harveststaging: crate::gpu::harvest::API_GPU_HARVEST_HARVESTSTAGING,
        #[cfg(feature = "gpu")]
    gpu_harvest_harvestlease: crate::gpu::harvest::API_GPU_HARVEST_HARVESTLEASE,
        #[cfg(feature = "gpu")]
    gpu_harvest_harvestpipeline: crate::gpu::harvest::API_GPU_HARVEST_HARVESTPIPELINE,
        #[cfg(feature = "gpu")]
    gpu_harvest_free: crate::gpu::harvest::API_GPU_HARVEST_FREE,
        #[cfg(feature = "gpu")]
    gpu_interned_pool_internstate: crate::gpu::interned_pool::API_GPU_INTERNED_POOL_INTERNSTATE,
        #[cfg(feature = "gpu")]
    gpu_interned_pool_free: crate::gpu::interned_pool::API_GPU_INTERNED_POOL_FREE,
        #[cfg(feature = "gpu")]
    gpu_phase_framedriver: crate::gpu::phase::API_GPU_PHASE_FRAMEDRIVER,
        #[cfg(feature = "gpu")]
    gpu_phase_simulatea: crate::gpu::phase::API_GPU_PHASE_SIMULATEA,
        #[cfg(feature = "gpu")]
    gpu_phase_simulateb: crate::gpu::phase::API_GPU_PHASE_SIMULATEB,
        #[cfg(feature = "gpu")]
    gpu_phase_harvestphase: crate::gpu::phase::API_GPU_PHASE_HARVESTPHASE,
        #[cfg(feature = "gpu")]
    gpu_phase_boundaryphase: crate::gpu::phase::API_GPU_PHASE_BOUNDARYPHASE,
        #[cfg(feature = "gpu")]
    gpu_phase_retiredphase: crate::gpu::phase::API_GPU_PHASE_RETIREDPHASE,
        #[cfg(feature = "gpu")]
    gpu_phase_compactedphase: crate::gpu::phase::API_GPU_PHASE_COMPACTEDPHASE,
        #[cfg(feature = "gpu")]
    gpu_readback_free: crate::gpu::readback::API_GPU_READBACK_FREE,
        #[cfg(feature = "gpu")]
    gpu_region_regionpool: crate::gpu::region::API_GPU_REGION_REGIONPOOL,
        #[cfg(feature = "gpu")]
    gpu_scatter_write_scatterwritepipeline: crate::gpu::scatter_write::API_GPU_SCATTER_WRITE_SCATTERWRITEPIPELINE,
        #[cfg(feature = "gpu")]
    gpu_scene_store_cellgpustate: crate::gpu::scene_store::API_GPU_SCENE_STORE_CELLGPUSTATE,
        #[cfg(feature = "gpu")]
    gpu_scene_store_scenegpustore: crate::gpu::scene_store::API_GPU_SCENE_STORE_SCENEGPUSTORE,
        #[cfg(feature = "gpu")]
    gpu_shared_textures_table: crate::gpu::shared_textures::API_GPU_SHARED_TEXTURES_TABLE,
        #[cfg(feature = "gpu")]
    gpu_shared_textures_free: crate::gpu::shared_textures::API_GPU_SHARED_TEXTURES_FREE,
        #[cfg(feature = "gpu")]
    gpu_slot_allocator_slotallocator: crate::gpu::slot_allocator::API_GPU_SLOT_ALLOCATOR_SLOTALLOCATOR,
        #[cfg(feature = "gpu")]
    gpu_system_binding_bufferresolveerror_display: crate::gpu::system_binding::API_GPU_SYSTEM_BINDING_BUFFERRESOLVEERROR_DISPLAY,
        #[cfg(feature = "gpu")]
    gpu_system_binding_gpusystemcontext: crate::gpu::system_binding::API_GPU_SYSTEM_BINDING_GPUSYSTEMCONTEXT,
        #[cfg(feature = "gpu")]
    gpu_tier_tier: crate::gpu::tier::API_GPU_TIER_TIER,
        #[cfg(feature = "gpu")]
    gpu_tier_tiererror_display: crate::gpu::tier::API_GPU_TIER_TIERERROR_DISPLAY,
        #[cfg(feature = "gpu")]
    gpu_tier_tierstats_addassign: crate::gpu::tier::API_GPU_TIER_TIERSTATS_ADDASSIGN,
        #[cfg(feature = "gpu")]
    gpu_tier_tierengine: crate::gpu::tier::API_GPU_TIER_TIERENGINE,
        #[cfg(feature = "gpu")]
    gpu_tier_layout_layouterror_display: crate::gpu::tier_layout::API_GPU_TIER_LAYOUT_LAYOUTERROR_DISPLAY,
        #[cfg(feature = "gpu")]
    gpu_tier_layout_free: crate::gpu::tier_layout::API_GPU_TIER_LAYOUT_FREE,
        #[cfg(feature = "gpu")]
    gpu_tracker_submissiontracker: crate::gpu::tracker::API_GPU_TRACKER_SUBMISSIONTRACKER,
        #[cfg(feature = "gpu")]
    gpu_var_len_pool_free: crate::gpu::var_len_pool::API_GPU_VAR_LEN_POOL_FREE,
        #[cfg(feature = "gpu")]
    gpu_view_upload_viewtokenbuffers: crate::gpu::view_upload::API_GPU_VIEW_UPLOAD_VIEWTOKENBUFFERS,
        #[cfg(feature = "gpu")]
    gpu_vram_free: crate::gpu::vram::API_GPU_VRAM_FREE,
        #[cfg(feature = "gpu")]
    gpu_world_mirror_generationmirror: crate::gpu::world_mirror::API_GPU_WORLD_MIRROR_GENERATIONMIRROR,
        #[cfg(feature = "gpu")]
    gpu_world_mirror_gpumirrorhandle: crate::gpu::world_mirror::API_GPU_WORLD_MIRROR_GPUMIRRORHANDLE,
        #[cfg(feature = "gpu")]
    gpu_world_mirror_free: crate::gpu::world_mirror::API_GPU_WORLD_MIRROR_FREE,
};
