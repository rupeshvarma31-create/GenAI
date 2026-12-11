# agents/tests/test_segmentation_agent.py
from unittest.mock import patch
from agents.schemas import SegmentationResult

def test_segmentation_agent_returns_result():
    mock = SegmentationResult(mask_path="minio://masks/s1.nii.gz",
                              dice_consensus=0.85,
                              whole_tumor_volume_cm3=10.2,
                              regions={"WT": 0.85, "TC": 0.72, "ET": 0.65})
    with patch("agents.segmentation_agent.run_ensemble", return_value=mock):
        from agents.segmentation_agent import run_segmentation_agent
        result = run_segmentation_agent("scan-1", "/tmp/scan.nii.gz")
    assert result["dice_consensus"] == 0.85

def test_voxel_majority_vote_shape():
    import numpy as np
    from agents.segmentation_agent import voxel_majority_vote
    masks = [np.zeros((2, 2, 2), dtype=np.uint8),
             np.ones((2, 2, 2), dtype=np.uint8),
             np.ones((2, 2, 2), dtype=np.uint8)]
    result = voxel_majority_vote(masks)
    assert result.shape == (2, 2, 2)
    assert result.sum() == 8
