"""Full-fidelity C++17 + Python TFT Set 19 Match & 8x7 Hex-Grid Combat Simulator."""

from .catalog import Set19Catalog, get_sim_catalog
from .combat_wrapper import (
    BoardUnitInstance,
    CombatOutcome,
    TeamCombatBuffs,
    compute_active_traits,
    compute_player_damage,
    simulate_hex_combat,
)
from .gym_env import (
    FOP_AUGMENT,
    FOP_BENCH_BOARD_HEX,
    FOP_BUY_SHOP,
    FOP_BUY_XP,
    FOP_DEPLOY_TO_HEX,
    FOP_END_TURN,
    FOP_EQUIP_TO_HEX,
    FOP_MOVE_BOARD_HEX,
    FOP_PICK_ANVIL,
    FOP_PICK_CAROUSEL,
    FOP_REROLL,
    FOP_SELL_BENCH,
    FOP_SELL_BOARD,
    HYBRID_ACTIONS,
    MICRO_NUM_ACTIONS,
    NUM_FACTORIZED_OPS,
    TFTSet19Env,
    run_parallel_rollouts,
)
from .match_engine import PlayerState, TFTSet19MatchEngine
from .self_play import MultiAgentSelfPlayEnv, SeatTrajectory, heuristic_hybrid_policy
from .telemetry_to_dataset import build_real_dataset

__all__ = [
    "Set19Catalog",
    "get_sim_catalog",
    "BoardUnitInstance",
    "TeamCombatBuffs",
    "CombatOutcome",
    "compute_active_traits",
    "compute_player_damage",
    "simulate_hex_combat",
    "PlayerState",
    "TFTSet19MatchEngine",
    "TFTSet19Env",
    "HYBRID_ACTIONS",
    "MICRO_NUM_ACTIONS",
    "NUM_FACTORIZED_OPS",
    "FOP_END_TURN",
    "FOP_BUY_SHOP",
    "FOP_REROLL",
    "FOP_BUY_XP",
    "FOP_SELL_BENCH",
    "FOP_SELL_BOARD",
    "FOP_DEPLOY_TO_HEX",
    "FOP_MOVE_BOARD_HEX",
    "FOP_BENCH_BOARD_HEX",
    "FOP_EQUIP_TO_HEX",
    "FOP_AUGMENT",
    "FOP_PICK_CAROUSEL",
    "FOP_PICK_ANVIL",
    "run_parallel_rollouts",
    "MultiAgentSelfPlayEnv",
    "SeatTrajectory",
    "heuristic_hybrid_policy",
    "build_real_dataset",
]
