"""Validated controller configuration."""

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from reliquary_sandbox.attest.records import MAX_CALL_IMAGES
from reliquary_sandbox.episode_task import (
    EGRESS_PROFILE,
    IMAGE_DIGEST,
    VERIFIERS_ENTRY,
    VERIFIERS_ENTRY_PREFIX,
)
from reliquary_sandbox.observation import MAX_ARGUMENT_BYTES

ENTRY_POINT = r"[A-Za-z_][\w.]*:[A-Za-z_]\w*"
"""An `episode_envs` value naming a `sandbox_task(split, index)` factory."""
MAX_TRANSCRIPT_BYTES = 8 * 1024**2
"""A signed transcript, as validators receive it (compact UTF-8 JSON, ensure_ascii=False:
`{"token", "records"}`), never exceeds this: Catalyst's wire cap for a submission."""
RECORD_OVERHEAD_BYTES = 8 * 1024
"""A record's keys, numbers, ids, short texts and signature, generously."""
FINAL_FACTS_BYTES = 64 * 1024
"""The grader's canonical facts cap (grader.MAX_FACTS_BYTES)."""


def transcript_reserve_bytes(output_cap_bytes: int, image_bytes: int = 0, images_max: int = 0) -> int:
    """The most one more call record plus the final record can add to a transcript: a
    bash output of `output_cap_bytes` raw bytes serialises to at most 6x (a control byte
    becomes `\\u00XX`; an invalid byte, U+FFFD, is 3); an edit output repeats its path
    (at most the argument limit); the arguments are at most MAX_ARGUMENT_BYTES canonical,
    which is how they serialise here too. A reliquary-tools/3 call also carries up to
    `images_max` images of `image_bytes` data URI characters in all (ASCII, each quoted and
    comma-separated); a legacy session passes neither."""
    output = max(6 * output_cap_bytes, MAX_ARGUMENT_BYTES + 1024)
    call = output + MAX_ARGUMENT_BYTES + RECORD_OVERHEAD_BYTES + image_bytes + 3 * images_max
    return call + FINAL_FACTS_BYTES + RECORD_OVERHEAD_BYTES


TRANSCRIPT_ROOM_BYTES = 128 * 1024
"""What the cap must leave past the reserve (`validate_transcript_room`)."""


def serves_tools_v3(settings: Any) -> bool:
    """Whether the transcript cap holds a reliquary-tools/3 call full of images and the final
    with room to spare; when not, the machine serves only the legacy tools versions."""
    return (settings.episode_max_transcript_bytes - transcript_reserve_bytes(
        settings.episode_output_cap_bytes, settings.episode_call_image_bytes,
        settings.episode_call_images_max) >= TRANSCRIPT_ROOM_BYTES)


def _http_url(value: str, name: str, allow_path: bool) -> str:
    from urllib.parse import urlparse

    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{name} must be an HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or (
        parsed.path.strip("/") and not allow_path
    ):
        raise ValueError(f"{name} must be an origin without credentials or path")
    if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(f"non-loopback {name} must use HTTPS")
    return value.rstrip("/")


def egress_env(profile: dict[str, Any]) -> dict[str, str]:
    """The env vars an online box gets: its profile's proxy for every proxy-aware tool
    (pip, uv, apt, curl, git, npm), then the profile's own (e.g. index pins)."""
    proxy = str(profile["proxy"])
    env = {name: proxy for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")}
    env.update(NO_PROXY="localhost,127.0.0.1,::1", no_proxy="localhost,127.0.0.1,::1")
    env.update(profile.get("env") or {})
    return env


MAX_PRESENT_WINDOW_S = 120
"""The validator's PRESENT_WINDOW_S: it stops holding a token's place after this long."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RELIQUARY_SANDBOX_", extra="ignore")

    tokens: dict[str, str]
    state_dir: Path = Path("data")
    public_base_url: str = "http://127.0.0.1:8000"
    docker_host: str | None = None
    docker_runtime: str = "runsc"
    require_gvisor: bool = True
    allowed_images: list[str] = Field(default_factory=lambda: ["reliquary-sandbox-guest:0.1.0"])
    default_image: str = "reliquary-sandbox-guest:0.1.0"
    memory_limit: str = "1g"
    nano_cpus: int = Field(default=1_000_000_000, ge=1)
    pids_limit: int = Field(default=128, ge=16, le=4096)
    workspace_size_bytes: int = Field(default=5 * 1024**3, ge=1024**2)
    tmp_size_bytes: int = Field(default=64 * 1024**2, ge=1024**2)
    max_file_bytes: int = Field(default=16 * 1024**2, ge=1024)
    max_snapshot_bytes: int = Field(default=16 * 1024**2, ge=1024)
    max_snapshot_files: int = Field(default=1000, ge=1)
    max_output_bytes: int = Field(default=1024**2, ge=1024)
    default_uid: int = Field(default=1000, ge=1)
    docker_connect_timeout: int = Field(default=10, ge=1, le=60)
    max_sandboxes_per_tenant: int = Field(default=16, ge=1)
    max_cpu_per_tenant: float = Field(default=16, gt=0, allow_inf_nan=False)
    max_memory_gb_per_tenant: float = Field(default=16, gt=0, allow_inf_nan=False)
    max_timeout_minutes: int = Field(default=120, ge=1)
    max_command_seconds: int = Field(default=300, ge=1)
    reaper_interval_seconds: float = Field(default=5, ge=0.1)
    gateway_token_seconds: int = Field(default=900, ge=60, le=3600)
    max_checkpoints_per_tenant: int = Field(default=64, ge=1)
    retention_days: int = Field(default=7, ge=1, le=365)
    max_terminal_records_per_tenant: int = Field(default=1000, ge=1)

    # Signed episodes. Off by default; see docs/deployment.md, "Episode hosts".
    episodes_enabled: bool = False
    machine_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    machine_key_file: Path | None = None
    machine_key_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    validator_public_keys: dict[str, str] = Field(default_factory=dict)
    episode_images: list[str] = Field(default_factory=list)
    # Customer env versions served by `reliquary_sandbox_verifiers.customer:sandbox_task`: their frozen files
    # (reliquary_sandbox.customer_versions); the images of the qualified ones are approved with episode_images.
    episode_customer_dir: Path | None = None
    episode_envs: dict[str, str] = Field(default_factory=dict)
    # Per verifiers env (`verifiers:` entries only): VerifiersEnvOptions as JSON.
    episode_env_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Per env, the identity it is served under in place of its code's (episodes/pins.py): pinned across gateway
    # changes that leave grading as it was, so open orders keep their gateways; dropped when grading changes.
    episode_env_package_pins: dict[str, str] = Field(default_factory=dict)
    # Serve a verifiers env that is not an installed distribution (tests only).
    episode_allow_unpackaged_verifiers: bool = False
    episode_capacity: int = Field(default=4, ge=1, le=512)
    episode_nano_cpus: int = Field(default=2_000_000_000, ge=100_000_000)
    # CPU (thousandths of a CPU) and memory all live episodes' agent boxes may reserve: each
    # episode reserves its box's CPUs and its memory budget. Both or neither; unset = slots only. The
    # reservable CPU is the total x episode_cpu_overcommit (measured at qualification: agent boxes idle
    # while the miner runs its model). Grading boxes run in the grading pool (episode_grading_*).
    episode_cpu_millis_total: int | None = Field(default=None, ge=100)
    episode_memory_bytes_total: int | None = Field(default=None, ge=64 * 1024**2)
    episode_cpu_overcommit: float = Field(default=1.0, ge=1.0, le=4.0)
    # The grading pool: what grading boxes may use at once. Both or neither; required
    # when the totals above are set.
    episode_grading_cpu_millis_total: int | None = Field(default=None, ge=100)
    episode_grading_memory_bytes_total: int | None = Field(default=None, ge=64 * 1024**2)
    # A session token presented later than its `issued_at` plus this many seconds is refused 401, unsigned
    # and unspent (an unpresented token never squats a place later). RL machines: 120, the
    # validator's PRESENT_WINDOW_S; corpus machines: unset.
    episode_present_window_s: int | None = Field(default=None, ge=10)
    episode_max_memory_bytes: int = Field(default=8 * 1024**3, ge=64 * 1024**2)
    episode_max_pids: int = Field(default=1024, ge=16, le=65536)
    episode_max_disk_bytes: int = Field(default=10 * 1024**3, ge=64 * 1024**2)
    episode_max_wall_s: int = Field(default=4 * 3600, ge=60)
    episode_max_calls: int = Field(default=512, ge=1, le=100_000)
    episode_max_cpu_s: int = Field(default=3600, ge=1)
    episode_max_call_timeout_s: int = Field(default=600, ge=1, le=24 * 3600)
    episode_output_cap_bytes: int = Field(default=65536, ge=1024, le=16 * 1024**2)
    # The argument size limit is not a setting: it is reliquary_sandbox.observation's
    # MAX_ARGUMENT_BYTES, shared with the miners' and validators' renderer.
    episode_edit_max_bytes: int = Field(default=4 * 1024**2, ge=1024, le=64 * 1024**2)
    # A reliquary-tools/3 call's images, signed apart from its text (which alone has the
    # output cap): at most this many, of at most this many data URI characters in all.
    episode_call_images_max: int = Field(default=8, ge=0, le=MAX_CALL_IMAGES)
    episode_call_image_bytes: int = Field(default=4 * 1024**2, ge=0, le=MAX_TRANSCRIPT_BYTES)
    episode_grader_output_bytes: int = Field(default=32 * 1024**2, ge=1024)
    # Bytes of the episode's transcript as compact UTF-8 JSON (`{"token", "records"}`,
    # ensure_ascii=False), at most MAX_TRANSCRIPT_BYTES. A call is always recorded; when
    # what is left could not hold one more worst-case call and the final
    # (`transcript_reserve_bytes`), the episode ends budget_exhausted, so the signed
    # transcript, final included, never passes this.
    episode_max_transcript_bytes: int = Field(default=MAX_TRANSCRIPT_BYTES, ge=256 * 1024,
                                              le=MAX_TRANSCRIPT_BYTES)
    episode_grading_attempts: int = Field(default=2, ge=1, le=5)
    # A grading box's create + first CPU read; past it the attempt is ours. At most
    # the grader's RETRY_MARGIN_S (120), so a grade step keeps its full timeout.
    episode_grading_create_timeout_s: float = Field(default=90, gt=0, le=120)
    episode_retention_days: int = Field(default=7, ge=1, le=365)
    episode_cpu_source: Literal["docker", "cgroupfs"] = "docker"
    episode_cgroup_root: Path = Path("/sys/fs/cgroup")
    episode_allow_unquoted_disk: bool = False
    # A static busybox on the host, bind-mounted read-only into every box: all
    # plumbing (runner, kill, file I/O) runs from it, never from the image.
    episode_helper_busybox: Path | None = None
    episode_helper_busybox_sha256: str | None = None
    episode_docker_pidfile: Path = Path("/var/run/docker.pid")
    episode_fault_settle_s: float = Field(default=1.0, ge=0, le=30)
    episode_runsc_version: str = "release-20260928.0"
    # Where task boxes run: local Docker + gVisor, or forks of per-image snapshots on
    # Cathedral confidential rooms (episodes/cathedral_runtime.py).
    episode_boxes_backend: Literal["docker", "cathedral"] = "docker"
    cathedral_api_url: str = "https://cathedral.computer"
    cathedral_key_file: Path | None = None
    cathedral_template: Literal["sealed-1x2", "sealed-2x4", "sealed-4x8", "sealed-8x16"] = "sealed-2x4"
    # Static rq-setuid (helpers/rq-setuid.c), installed with the busybox in every snapshot.
    cathedral_setuid_helper: Path | None = None
    cathedral_setuid_helper_sha256: str | None = None
    # Online boxes: "none" refuses them; else the room's egress policy.
    cathedral_egress: Literal["none", "internet", "allowlist"] = "none"
    cathedral_egress_allowlist: list[str] = Field(default_factory=list, max_length=256)
    cathedral_snapshot_ttl_s: int = Field(default=604_800, ge=3600, le=604_800)
    # The main capacity knob: how many images keep a snapshot (fork in seconds); the others cold-start from their
    # import. One snapshot forks as many rooms as Cathedral has places (192 at once measured 2026-12-09), so this
    # bounds how many distinct hot images are fast, not how many boxes run.
    cathedral_max_snapshots: int = Field(default=90, ge=1, le=1000)
    cathedral_snapshot_min_uses: int = Field(default=2, ge=1, le=1000)
    cathedral_snapshot_parallel: int = Field(default=4, ge=1, le=32)
    cathedral_import_timeout_s: float = Field(default=1800, ge=60)
    cathedral_create_timeout_s: float = Field(default=180, ge=10, le=900)
    # A fork the pool refuses (full) or still not running after this long is abandoned for a cold start from the
    # image's import, as fast as a fork once the image is on the host (2026-12-09).
    cathedral_fork_fallback_s: float = Field(default=60, ge=5, le=900)
    # Sizes besides cathedral_template that also keep snapshots and ready forks: a box is given the smallest size
    # holding its CPUs and memory, so a light env (e.g. sealed-1x2) forks instead of cold-starting.
    cathedral_extra_templates: list[Literal["sealed-1x2", "sealed-2x4", "sealed-4x8", "sealed-8x16"]] = Field(
        default_factory=list, max_length=3)
    cathedral_retry_window_s: float = Field(default=90, ge=0, le=600)
    """How long a Cathedral call safe to repeat (reads, keyed writes) is retried on 429/5xx."""
    # Booted forks kept ready per served image, and how long one may wait before it is renewed.
    cathedral_pool_per_image: int = Field(default=0, ge=0, le=64)
    # After a miss (a box asked of an image with no ready fork), ask once for the rest of its group: this many
    # minus the boxes that already missed, at most once per image per cathedral_pool_idle_s (an RL group's 16
    # rollouts). Leave 0 on gateways serving evals and orders (one or two boxes per task): every burst fork
    # there is a room nobody takes. Asked in one batch create once at least cathedral_pool_batch_min.
    cathedral_pool_burst: int = Field(default=0, ge=0, le=256)
    cathedral_pool_batch_min: int = Field(default=4, ge=2, le=1000)
    cathedral_pool_idle_s: float = Field(default=3600, ge=60, le=72_000)
    # Ready or booting pool forks, all images together. Each one holds credit (rate x its short lifetime).
    cathedral_pool_max_rooms: int = Field(default=32, ge=0, le=1000)
    # After a 402 (the account cannot cover a hold), the pool asks for no fork for this long.
    cathedral_credit_backoff_s: float = Field(default=300, ge=10, le=86_400)
    cathedral_maintenance_s: float = Field(default=10, ge=1, le=3600)
    # The verifiers bridge's scoring processes (docs/deployment.md, "The scoring users").
    # Slot i runs as uid:gid scoring_uid_base + i; scoring_slots must be at least the
    # number of episodes grading at once (episode_capacity; refused otherwise when a
    # verifiers entry is configured).
    scoring_uid_base: int = Field(default=200000, ge=1000)
    scoring_slots: int = Field(default=64, ge=1, le=4096)
    scoring_tmp_root: Path | None = None
    scoring_wrapper: Path = Path("/usr/local/libexec/reliquary-scoring-python")
    heartbeat_url: str | None = None
    heartbeat_interval_seconds: float = Field(default=5, ge=0.5, le=300)
    # How often the episode host checks (preflight without the quota probe) run;
    # `/readyz` serves the last verdict.
    episode_host_check_seconds: float = Field(default=30, ge=0.01, le=3600)
    # Per-box limits beyond memory/CPU/pids/disk blocks (docs/egress.md, "Gateway limits"); unset = off.
    # Inodes of a box's writable layer (an xfs project inode limit next to Docker's block limit).
    episode_box_inodes: int | None = Field(default=None, ge=1000)
    # Opens are refused (503, signed, retryable) while the Docker filesystem has less free space.
    episode_min_free_disk_bytes: int | None = Field(default=None, ge=0)
    # Disk throughput and operations per second of each box on the Docker filesystem's device.
    episode_disk_read_bps: int | None = Field(default=None, ge=1024**2)
    episode_disk_write_bps: int | None = Field(default=None, ge=1024**2)
    episode_disk_read_iops: int | None = Field(default=None, ge=10)
    episode_disk_write_iops: int | None = Field(default=None, ge=10)
    # HTTP requests per second (and burst) per credential (episode key, tenant token) and per
    # client address (Caddy's X-Forwarded-For from loopback); 0 = no limit.
    api_rate_per_key: float = Field(default=0, ge=0)
    api_burst_per_key: float = Field(default=40, ge=1)
    api_rate_per_ip: float = Field(default=0, ge=0)
    api_burst_per_ip: float = Field(default=200, ge=1)
    # Controlled egress (docs/egress.md), off unless profiles are set: the Docker network
    # (internal bridge, inter-box traffic off) online boxes join, each profile's proxy URL
    # (`http://<bridge ip>:<port>`, the egress proxy's listener for it) and the env vars it
    # adds to online boxes, and the profiles each env may use.
    episode_egress_network: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
    episode_egress_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    episode_egress_envs: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_egress(self):
        from urllib.parse import urlparse

        for name, profile in self.episode_egress_profiles.items():
            if not EGRESS_PROFILE.fullmatch(name):
                raise ValueError(f"egress profile {name!r}: names are [a-z][a-z0-9-]{{0,31}}")
            if set(profile) - {"proxy", "env"}:
                raise ValueError(f"egress profile {name!r}: only 'proxy' and 'env' are known")
            proxy = urlparse(str(profile.get("proxy", "")))
            if (proxy.scheme != "http" or not proxy.hostname or not proxy.port
                    or proxy.path.strip("/") or proxy.username):
                raise ValueError(f"egress profile {name!r}: proxy must be http://<ip>:<port>")
            env = profile.get("env", {})
            if not isinstance(env, dict) or not all(
                    isinstance(k, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", k)
                    and isinstance(v, str) and len(v) <= 4096 for k, v in env.items()):
                raise ValueError(f"egress profile {name!r}: env maps variable names to strings")
        for env, profiles in self.episode_egress_envs.items():
            unknown = [p for p in profiles if p not in self.episode_egress_profiles]
            if unknown:
                raise ValueError(f"episode_egress_envs[{env!r}] names unknown profiles {unknown}")
        if self.episode_egress_profiles and not self.episode_egress_network:
            raise ValueError("egress profiles need episode_egress_network")
        return self

    def egress_profile_for(self, env: str, profile: str) -> dict[str, Any] | None:
        """The profile when `env` may use it on this machine, else None."""
        if profile not in self.episode_egress_envs.get(env, ()):
            return None
        return self.episode_egress_profiles.get(profile)

    @field_validator("tokens")
    @classmethod
    def validate_tokens(cls, value):
        if not value or len(set(value.values())) != len(value):
            raise ValueError("unique tenant API keys are required")
        for tenant, token in value.items():
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tenant):
                raise ValueError("tenant names must contain letters, numbers, underscores or hyphens")
            if len(token) < 32 or any(c.isspace() for c in token):
                raise ValueError("API keys must contain at least 32 non-whitespace characters")
        return value

    @field_validator("public_base_url")
    @classmethod
    def validate_url(cls, value):
        return _http_url(value, "public_base_url", allow_path=False)

    @field_validator("heartbeat_url")
    @classmethod
    def validate_heartbeat_url(cls, value):
        return None if value is None else _http_url(value, "heartbeat_url", allow_path=True)

    @model_validator(mode="after")
    def validate_runtime(self):
        if self.require_gvisor and self.docker_runtime != "runsc":
            raise ValueError("gVisor requires the runsc runtime")
        if self.default_image not in self.allowed_images:
            raise ValueError("default_image must be allowlisted")
        return self

    @model_validator(mode="after")
    def validate_transcript_room(self):
        if (self.episode_max_transcript_bytes - transcript_reserve_bytes(
                self.episode_output_cap_bytes) < TRANSCRIPT_ROOM_BYTES):
            raise ValueError("episode_max_transcript_bytes must exceed "
                             "transcript_reserve_bytes(episode_output_cap_bytes) by 128 KiB "
                             "(lower episode_output_cap_bytes)")
        return self

    @model_validator(mode="after")
    def validate_episodes(self):
        if not self.episodes_enabled:
            return self
        if (self.episode_cpu_millis_total is None) != (self.episode_memory_bytes_total is None):
            raise ValueError("episode_cpu_millis_total and episode_memory_bytes_total go together")
        if (self.episode_grading_cpu_millis_total is None) != (self.episode_grading_memory_bytes_total is None):
            raise ValueError("episode_grading_cpu_millis_total and episode_grading_memory_bytes_total go together")
        if self.episode_cpu_millis_total is not None and self.episode_grading_cpu_millis_total is None:
            raise ValueError("a machine that reserves episode resources needs a grading pool "
                             "(episode_grading_cpu_millis_total, episode_grading_memory_bytes_total)")
        if self.episode_cpu_millis_total is not None and not (
                self.episode_present_window_s is not None and self.episode_present_window_s <= MAX_PRESENT_WINDOW_S):
            raise ValueError("a machine that reserves episode resources needs episode_present_window_s "
                             f"(10 to {MAX_PRESENT_WINDOW_S}): the validator releases an unpresented token's "
                             "place after that long")
        from reliquary_sandbox.attest import public_key_from_b64

        if not (self.machine_id and self.machine_key_file and self.machine_key_id):
            raise ValueError("episodes require machine_id, machine_key_file and machine_key_id")
        if not self.validator_public_keys:
            raise ValueError("episodes require at least one validator public key")
        for key in self.validator_public_keys.values():
            public_key_from_b64(key)
        if not self.episode_images or any(
            not IMAGE_DIGEST.fullmatch(image) for image in self.episode_images
        ):
            raise ValueError("episode images must be listed and pinned by digest (repo@sha256:...)")
        if not self.machine_key_file.is_file():
            raise ValueError("machine_key_file does not exist")
        if not self.episode_helper_busybox or not self.episode_helper_busybox.is_file():
            raise ValueError("episode_helper_busybox must point to an existing static busybox")
        if not re.fullmatch(r"[0-9a-f]{64}", self.episode_helper_busybox_sha256 or ""):
            raise ValueError("episode_helper_busybox_sha256 must pin the busybox (64 hex digits)")
        if self.episode_boxes_backend == "cathedral":
            if not self.cathedral_key_file or not self.cathedral_key_file.is_file():
                raise ValueError("the cathedral backend needs cathedral_key_file")
            if not self.cathedral_setuid_helper or not self.cathedral_setuid_helper.is_file():
                raise ValueError("the cathedral backend needs cathedral_setuid_helper")
            if not re.fullmatch(r"[0-9a-f]{64}", self.cathedral_setuid_helper_sha256 or ""):
                raise ValueError("cathedral_setuid_helper_sha256 must pin rq-setuid (64 hex digits)")
            if self.cathedral_egress == "allowlist" and not self.cathedral_egress_allowlist:
                raise ValueError("cathedral_egress allowlist needs cathedral_egress_allowlist")
        if not all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", env) for env in self.episode_envs):
            raise ValueError("episode_envs names must contain letters, numbers, underscores or hyphens")
        if not self.episode_envs or not all(
            VERIFIERS_ENTRY.fullmatch(entry) if entry.startswith(VERIFIERS_ENTRY_PREFIX)
            else re.fullmatch(ENTRY_POINT, entry)
            for entry in self.episode_envs.values()
        ):
            raise ValueError("episode_envs maps env names to 'module:callable' entry points "
                             "or 'verifiers:<taskset-id>==<version>'")
        for env in self.episode_env_package_pins:
            if env not in self.episode_envs:
                raise ValueError(f"episode_env_package_pins[{env!r}] names an env not in episode_envs")
        for env in self.episode_env_options:
            if not VERIFIERS_ENTRY.fullmatch(self.episode_envs.get(env, "")):
                raise ValueError(f"episode_env_options[{env!r}] needs a verifiers entry in "
                                 "episode_envs")
        if (any(entry.startswith(VERIFIERS_ENTRY_PREFIX) for entry in self.episode_envs.values())
                and self.scoring_slots < self.episode_capacity):
            raise ValueError(f"scoring_slots ({self.scoring_slots}) must be at least "
                             f"episode_capacity ({self.episode_capacity}): every episode may "
                             "grade at once, each in a scoring process of its own slot")
        return self


def approved_episode_images(settings: Any) -> list[str]:
    """`settings.episode_images`, then the images of the qualified customer versions under
    `settings.episode_customer_dir` (re-listed at most every minute)."""
    from reliquary_sandbox.customer_versions import approved_images

    images = list(settings.episode_images)
    listed = approved_images(getattr(settings, "episode_customer_dir", None))
    return [*images, *(image for image in listed if image not in images)]
