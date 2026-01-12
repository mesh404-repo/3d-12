from ply2png import ply_bytes_to_grid_png_bytes
from duel_manager import duel_manager
from logger_config import logger


async def compare(prompt_bytes: bytes, ply1: bytes, ply2: bytes, device: str = "cuda") -> int:
    """
    Compare two PLY files and return which one is better.
    
    Args:
        prompt_bytes: The original prompt image bytes.
        ply1: First PLY file bytes.
        ply2: Second PLY file bytes.
        device: Device to use for processing.
        
    Returns:
        1 if first result is better, 2 if second result is better.
    """
    img1 = ply_bytes_to_grid_png_bytes(ply1, device)
    img2 = ply_bytes_to_grid_png_bytes(ply2, device)

    duel = await duel_manager.run_duel(prompt_bytes, img1, img2)

    logger.debug(f"Duel comparison issues: {duel.issues}")

    score1 = duel.score1[0] + duel.score1[1]
    score2 = duel.score2[0] + duel.score2[1]

    result = 1 if score1 <= score2 else 2
    logger.info(f"Comparison result: model {result} selected (scores: {score1} vs {score2})")
    return result