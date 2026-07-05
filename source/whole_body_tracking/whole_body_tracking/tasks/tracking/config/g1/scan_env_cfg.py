from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import whole_body_tracking.tasks.tracking.mdp as mdp
from whole_body_tracking.tasks.tracking.config.g1.flat_env_cfg import G1FlatEnvCfg
from whole_body_tracking.tasks.tracking.tracking_env_cfg import MySceneCfg


@configclass
class ScanSceneCfg(MySceneCfg):
    """Scene configuration with a ray-cast scandot sensor."""

    scandot = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class G1ScanEnvCfg(G1FlatEnvCfg):
    """G1 flat tracking environment with scandot height scan sensor."""

    scene: ScanSceneCfg = ScanSceneCfg(num_envs=4096, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()

        # sync scandot update rate with control frequency
        self.scene.scandot.update_period = self.decimation * self.sim.dt

        scandot_obs = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("scandot")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )
        self.observations.policy.scandot = scandot_obs

        self.observations.critic.scandot = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("scandot")},
            clip=(-1.0, 1.0),
        )
