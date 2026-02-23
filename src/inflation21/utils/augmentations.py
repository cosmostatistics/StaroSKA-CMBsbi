import torch


class RotateAndReflect:
    """
    Applies reflection (transpose) and 90° rotations to the LightCone data.
    Transformations are applied only in x and y directions.

    Attributes:
        idcs (list): Pairs (ref_idx, rot_idx); excludes (0,0) unless include_identity is True.

    Args:
        include_identity (bool): Include identity transformation if True.

    Method:
        __call__(x, idx): Transposes x if ref_idx non-zero, then rotates x by 90° rot_idx times.
    """

    def __init__(self, include_identity=True, just_identity=False):
        if just_identity:
            self.idcs = [(0, 0)]
        else:
            self.idcs = [(i, j) for i in range(2) for j in range(4)]
            if not include_identity:
                self.idcs.remove((0, 0))

    def __call__(self, x, idx):
        ref_idx, rot_idx = idx
        if ref_idx:
            x = x.transpose(1, 2)
        x = torch.rot90(x, k=rot_idx, dims=[1, 2])
        return x
