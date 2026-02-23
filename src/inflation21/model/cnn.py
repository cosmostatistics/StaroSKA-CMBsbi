from typing import Dict
import torch
from torch import nn


class ConvNet3D(nn.Module):

    def __init__(
        self, summary_dim: int, downsample: int, in_ch: int = 1, ch: int = 32
    ) -> None:
        """
        Initializes the adaptive CNN model.

        Args:
            params (dict): A dictionary containing the model parameters.
            input_shape (tuple): The shape of the input data (D, H, W).
            in_ch (int): Number of input channels. Defaults to 1.
            ch (int): Number of output channels for convolutional layers. Defaults to 32.
        """
        super(ConvNet3D, self).__init__()

        input_shape = (70 // downsample, 70 // downsample, 1000 // downsample)
        # input_shape = (140 // downsample, 140 // downsample, 2350 // downsample)
        # Dynamically compute kernel sizes based on input shape proportions
        # Original input and kernel definitions
        orig_input = (140, 140, 2350)
        orig_kernel1 = (3, 3, 102)  # For the first convolutional layer
        orig_kernel2 = (3, 3, 2)  # For subsequent layers

        # Compute scale factors for each dimension (H, W, D)
        scale_h = input_shape[0] / orig_input[0]
        scale_w = input_shape[1] / orig_input[1]
        scale_d = input_shape[2] / orig_input[2]

        # Compute kernel sizes by scaling the original kernels
        kernel1 = (
            max(2, round(orig_kernel1[0] * scale_h)),
            max(2, round(orig_kernel1[1] * scale_w)),
            max(2, round(orig_kernel1[2] * scale_d)),
        )
        kernel2 = (
            max(2, round(orig_kernel2[0] * scale_h)),
            max(2, round(orig_kernel2[1] * scale_w)),
            max(2, round(orig_kernel2[2] * scale_d)),
        )

        # Compute the stride for the first conv layer.
        # Original stride for the depth dimension is 102 (since 2350/23 ≈ 102)
        stride1 = (1, 1, max(1, round(102 * scale_d)))

        # Convolutional layers with dynamically calculated kernel and stride sizes
        self.conv_layers = nn.Sequential(
            nn.Conv3d(in_ch, ch, kernel_size=kernel1, stride=stride1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(ch, ch, kernel_size=kernel2, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 1), stride=(2, 2, 1)),
            nn.Conv3d(ch, 2 * ch, kernel_size=kernel2, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(
                2 * ch, 2 * ch, kernel_size=kernel2, bias=True, padding=(1, 1, 0)
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 1), stride=(2, 2, 1)),
            nn.Conv3d(2 * ch, 4 * ch, kernel_size=kernel2, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(
                4 * ch, 4 * ch, kernel_size=kernel2, bias=True, padding=(1, 1, 0)
            ),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1)),  # Adaptive pooling for fixed output size
        )

        self.flatten = nn.Flatten()

        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Linear(4 * ch, 128, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(128, summary_dim, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the CNN model.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        x = self.conv_layers(x)
        x = self.flatten(x)
        x = self.fc_layers(x)
        return x

    def transfer_overlapping_weights(self, src_ckpt_path: str) -> None:
        """
        Partially load a smaller model checkpoint into the current (larger)
        model. All parameters whose shapes match exactly are copied; for the
        final FC layer only the overlapping rows are copied.

        Parameters
        ----------
        src_ckpt_path : str
            Path to the checkpoint of the smaller model.
        """
        ckpt = torch.load(src_ckpt_path)

        if "summary_state_dict" not in ckpt:
            raise KeyError(
                f"'summary_state_dict' not found in checkpoint keys: {ckpt.keys()}"
            )

        src_sd: Dict[str, torch.Tensor] = ckpt["summary_state_dict"]
        dst_sd: Dict[str, torch.Tensor] = self.state_dict()

        # ------------------------------------------------
        # 1. Copy every tensor with an identical shape
        # ------------------------------------------------
        for name, src_param in src_sd.items():
            if name.startswith("fc_layers.6."):
                continue  # we'll handle the head next
            if name in dst_sd and dst_sd[name].shape == src_param.shape:
                dst_sd[name].copy_(src_param)

        # ------------------------------------------------
        # 2. Copy overlapping rows of the classification head
        # ------------------------------------------------
        src_w, src_b = src_sd["fc_layers.6.weight"], src_sd["fc_layers.6.bias"]
        dst_w, dst_b = dst_sd["fc_layers.6.weight"], dst_sd["fc_layers.6.bias"]

        n_overlap = min(src_w.size(0), dst_w.size(0))
        with torch.no_grad():  # no gradient tracking needed
            dst_w[:n_overlap].copy_(src_w[:n_overlap])
            dst_b[:n_overlap].copy_(src_b[:n_overlap])

        # ------------------------------------------------
        # 3. Load the modified state dict
        # ------------------------------------------------
        self.load_state_dict(dst_sd)

    @property
    def out_dim(self) -> int:
        """
        Returns the output dimension of the model.

        Returns:
            int: The output dimension.
        """
        return self.fc_layers[-1].out_features
