#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2024 Apple Inc. All Rights Reserved.
#
# ----------------------------------------------------------------------------------------------------------------------
#
#   Hugues THOMAS - 06/10/2023
#
#   KPConvX project: kpconv_blocks.py
#       > Define KPConv related blocks
#


import math
import torch
import torch.nn as nn
import numpy as np
from torch import Tensor
from torch.nn.init import kaiming_uniform_

from models.generic_blocks import gather, index_select, radius_gaussian, UnaryBlock, build_mlp

# ----------------------------------------------------------------------------------------------------------------------
#
#           Simple functions
#       \**********************/
#



# ----------------------------------------------------------------------------------------------------------------------
#
#           KPConv class
#       \******************/
#



class KPMini(nn.Module):

    def __init__(self,
                 channels: int,
                 shell_sizes: list,
                 radius: float,
                 sigma: float,
                 Cmid: int = 0,
                 shared_kp_data = None,
                 dimension: int = 3,
                 influence_mode: str = 'linear',
                 fixed_kernel_points: str = 'center',
                 norm_type: str = 'batch',
                 bn_momentum: float = 0.1,
                 activation: nn.Module = nn.LeakyReLU(0.1),
                 inf: float = 1e6):
        """
        Mini KPConv. Basically a depthwise KPConv with nearest aggregation optimized to run faster.
        Option to switch final multiplication with another operation
        Option to use MLP instead of kernel to get neighbor weights (then we are similar to PointNeXt)
        Args:
            channels                     (int): The number of channels.
            shell_sizes                 (list): The number of kernel points per shell.
            radius                     (float): The radius used for kernel point init.
            sigma                      (float): The influence radius of each kernel point.
            Cmid                         (int): Dimension of mid f. 0 for depthwise conv, > 0 for PointConv style
            shared_kp_data              (None): Optional data dict shared across the layer
            dimension                  (int=3): The dimension of the point space.
            influence_mode      (str='linear'): Influence function ('constant', 'linear', 'gaussian').
            fixed_kernel_points (str='center'): kernel points whose position is fixed ('none', 'center' or 'verticals').
            norm_type            (str='batch'): type of normalization used in layer ('group', 'batch', 'none')
            bn_momentum           (float=0.10): Momentum for batch normalization
            activation              (nn.Module: Activation function. Use None for no activation.
            inf (float=1e6): The value of infinity to generate the padding point.
        """
        super(KPMini, self).__init__()

        # Save parameters
        self.channels = channels
        self.shell_sizes = shell_sizes
        self.K = int(np.sum(shell_sizes))
        self.radius = radius
        self.sigma = sigma
        self.dimension = dimension
        self.influence_mode = influence_mode
        self.fixed_kernel_points = fixed_kernel_points
        self.inf = inf
        self.Cmid = Cmid

        # Initialize weights
        if Cmid > 0:
            self.weights = nn.Parameter(torch.zeros(size=(self.K, Cmid)), requires_grad=True)
            self.out_mlp = nn.Linear(Cmid * channels, channels)
        else:
            self.weights = nn.Parameter(torch.zeros(size=(self.K, channels)), requires_grad=True)

        # Reset parameters
        self.reset_parameters()

        # Initialize kernel points
        self.share_kp = shared_kp_data is not None
        self.first_kp = False

        if self.share_kp:
            self.first_kp = 'k_pts' not in shared_kp_data
            self.shared_kp_data = shared_kp_data
            if self.first_kp:
                self.shared_kp_data['k_pts'] = self.initialize_kernel_points()
            self.register_buffer("kernel_points", self.shared_kp_data['k_pts'])
        else:
            self.shared_kp_data = {}
            kernel_points = self.initialize_kernel_points()
            self.register_buffer("kernel_points", kernel_points)
            self.shared_kp_data['k_pts'] = kernel_points

        # Merge and aggregation function
        # self.merge_op = torch.add
        self.merge_op = torch.mul
        # self.aggr_op = lambda x, dim=0: torch.max(x, dim=dim)[0]
        self.aggr_op = torch.sum

        # Handle mlp case 
        if self.influence_mode == 'mlp':
            if Cmid > 0:
                # MLP does not have it final linear layer. It is the same as point conv
                self.delta_mlp = UnaryBlock(self.dimension, Cmid, norm_type, bn_momentum, activation)

            else:
                # Complete mlp
                self.delta_mlp = build_mlp(n_layers=2,
                                           Cin=self.dimension,
                                           Cmid=16,
                                           Cout=channels,
                                           norm_type=norm_type,
                                           bn_momentum=bn_momentum,
                                           activation=activation)


        return

    def reset_parameters(self):
        kaiming_uniform_(self.weights, a=math.sqrt(5))
        return

    def initialize_kernel_points(self) -> Tensor:
        """
        Initialize the kernel point positions in a sphere
        :return: the tensor of kernel points
        """
        K_points_numpy = getKernelPoints(self.radius,
                                      self.K)

        # return Parameter(torch.tensor(K_points_numpy, dtype=torch.float32),
        #                  requires_grad=False)
        return torch.tensor(K_points_numpy, dtype=torch.float32)

    @torch.no_grad()
    def get_neighbors_influences(self, q_pts: Tensor,
                                 s_pts: Tensor,
                                 neighb_inds: Tensor) -> Tensor:
        """
        Influence function of kernel points on neighbors.
        Args:
            q_points (Tensor): query points (M, 3).
            s_points (Tensor): support points carrying input features (N, 3).
            neighb_inds (LongTensor): neighbor indices of query points among support points (M, H).
        """

        if self.share_kp and not self.first_kp:

            # We use data already computed from the first KPConv of the layer
            influence_weights = self.shared_kp_data['infl_w']
            neighbors = self.shared_kp_data['neighb_p']
            neighbors_1nn = self.shared_kp_data['neighb_1nn']

        else:

            # Add a fake point in the last row for shadow neighbors
            s_pts = torch.cat((s_pts, torch.zeros_like(s_pts[:1, :]) + self.inf), 0)   # (N, 3) -> (N+1, 3)

            # Get neighbor points [n_points, n_neighbors, dim]
            # neighbors = s_pts[neighb_inds, :]  # (N+1, 3) -> (M, H, 3)
            neighbors = index_select(s_pts, neighb_inds, dim=0)  # (N+1, 3) -> (M, H, 3)

            # Center every neighborhood
            neighbors = neighbors - q_pts.unsqueeze(1)  # (M, H, 3)

            if self.influence_mode == 'mlp':
                neighbors *= 1 / self.radius   # -> (M, H, 3)
                neighbors_1nn = None
                influence_weights = None

            else:

                # Get Kernel point distances to neigbors
                differences = neighbors.unsqueeze(2) - self.kernel_points  # (M, H, 1, 3) x (K, 3) -> (M, H, K, 3)
                sq_distances = torch.sum(differences ** 2, dim=3)  # (M, H, K)

                # Get nearest kernel point (M, H), values < K
                nn_sq_dists, neighbors_1nn = torch.min(sq_distances, dim=2)

                influence_weights = None
                if self.influence_mode != 'constant':

                    # Get Kernel point influences
                    if self.influence_mode == 'linear':
                        # Influence decrease linearly with the distance, and get to zero when d = sigma.
                        influence_weights = torch.clamp(1 - torch.sqrt(nn_sq_dists) / self.sigma, min=0.0)  # (M, H)

                    elif self.influence_mode == 'gaussian':
                        # Influence in gaussian of the distance.
                        gaussian_sigma = self.sigma * 0.3
                        influence_weights = radius_gaussian(nn_sq_dists, gaussian_sigma)  # (M, H)
                    else:
                        raise ValueError("Unknown influence mode: : '{:s}'.  Should be 'constant', 'linear', or 'gaussian'".format(self.influence_mode))

            # Share with next kernels if necessary
            if self.share_kp:

                self.shared_kp_data['neighb_1nn'] = neighbors_1nn
                self.shared_kp_data['neighb_p'] = neighbors
                self.shared_kp_data['infl_w'] = influence_weights

        return influence_weights, neighbors, neighbors_1nn

    def forward(self, q_pts: Tensor,
                s_pts: Tensor,
                s_feats: Tensor,
                neighb_inds: Tensor) -> Tensor:
        """
        KPConv forward.
        Args:
            q_points (Tensor): query points (M, 3).
            s_points (Tensor): support points carrying input features (N, 3).
            s_feats (Tensor): input features values (N, C_in).
            neighb_inds (LongTensor): neighbor indices of query points among support points (M, H).
        Returns:
            q_feats (Tensor): output features carried by query points (M, C_out).
        """

        # Add a zero feature for shadow neighbors
        padded_s_feats = torch.cat((s_feats, torch.zeros_like(s_feats[:1, :])), 0)  # (N, C) -> (N+1, C)

        # Get the features of each neighborhood
        # neighbor_feats = gather(padded_s_feats, neighb_inds)  # (N+1, C) -> (M, H, C)
        neighbor_feats = index_select(padded_s_feats, neighb_inds, dim=0)

        # Get nearest kernel point (M, H) and weights applied to each neighbors (M, H)
        influence_weights, neighbors, neighbors_1nn = self.get_neighbors_influences(q_pts, s_pts, neighb_inds)

        if self.influence_mode == 'mlp':

            # Generate geometric encodings
            neighbors_weights = self.delta_mlp(neighbors) # (M, H, 3) -> (M, H, C)

        else:

            # Collect nearest kernel point weights -> (M, H, C or Cmid)
            neighbors_weights = gather(self.weights, neighbors_1nn)

            # Apply influence weights
            if self.influence_mode != 'constant':
                neighbors_weights *= influence_weights.unsqueeze(2)
        

        if self.Cmid > 0:

            # Apply weights via matmul
            intermediate_feats = torch.matmul(neighbors_weights.transpose(1, 2), neighbor_feats)  # (M, Cmid, H) x (M, H, C) -> (M, Cmid, C)

            # Final linear combination
            output_feats = self.out_mlp(intermediate_feats.view(-1, self.Cmid * self.channels))

        else:

            # Apply weights and summation
            output_feats = self.aggr_op(self.merge_op(neighbor_feats, neighbors_weights), dim=1)  # (M, H, C) -> (M, C)


        return output_feats

    def __repr__(self):

        repr_str = 'KPMini'
        repr_str += '(K: {:d}'.format(self.K)
        repr_str += ', C: {:d}'.format(self.channels)
        repr_str += ', r: {:.2f}'.format(self.radius)
        repr_str += ', sigma: {:.2f})'.format(self.sigma)

        return repr_str

# ----------------------------------------------------------------------------------------------------------------------
#
#   Hugues THOMAS - 06/10/2023
#
#   KPConvX project: generic_blocks.py
#       > Define generic network blocks
#
#
#
#      0=================================0
#      |    Kernel Point Convolutions    |
#      0=================================0
#
#
# ----------------------------------------------------------------------------------------------------------------------
#
#      Define network blocks
#
# ----------------------------------------------------------------------------------------------------------------------
#
#      Hugues THOMAS - 06/03/2020
#

# ----------------------------------------------------------------------------------------------------------------------
#
#           Simple functions
#       \**********************/
#


def index_select(inputs: Tensor, indices: Tensor, dim: int) -> Tensor:
    """Advanced indices select.
    Returns a tensor `output` which indexes the `inputs` tensor along dimension `dim` using the entries in `indices`
    which is a `LongTensor`.
    Different from `torch.indices_select`, `indices` does not have to be 1-D. The `dim`-th dimension of `inputs` will
    be expanded to the number of dimensions in `indices`.
    For example, suppose the shape `inputs` is $(a_0, a_1, ..., a_{n-1})$, the shape of `indices` is
    $(b_0, b_1, ..., b_{m-1})$, and `dim` is $i$, then `output` is $(n+m-1)$-d tensor, whose shape is
    $(a_0, ..., a_{i-1}, b_0, b_1, ..., b_{m-1}, a_{i+1}, ..., a_{n-1})$.
    Args:
        inputs (Tensor): (a_0, a_1, ..., a_{n-1})
        indices (LongTensor): (b_0, b_1, ..., b_{m-1})
        dim (int): The dimension to index.
    Returns:
        output (Tensor): (a_0, ..., a_{dim-1}, b_0, ..., b_{m-1}, a_{dim+1}, ..., a_{n-1})
    """
    outputs = inputs.index_select(dim, indices.view(-1))

    if indices.dim() > 1:
        if dim < 0:
            dim += inputs.dim()
        output_shape = inputs.shape[:dim] + indices.shape + inputs.shape[dim + 1 :]
        outputs = outputs.view(*output_shape)

    return outputs


def gather(x, idx, method=2):
    """
    implementation of a custom gather operation for faster backwards.
    :param x: input with shape [N, D_1, ... D_d]
    :param idx: indexing with shape [n_1, ..., n_m]
    :param method: Choice of the method
    :return: x[idx] with shape [n_1, ..., n_m, D_1, ... D_d]
    """

    if method == 0:
        return x[idx]
    elif method == 1:
        x = x.unsqueeze(1)
        x = x.expand((-1, idx.shape[-1], -1))
        idx = idx.unsqueeze(2)
        idx = idx.expand((-1, -1, x.shape[-1]))
        return x.gather(0, idx)
    elif method == 2:
        for i, ni in enumerate(idx.size()[1:]):
            x = x.unsqueeze(i+1)
            new_s = list(x.size())
            new_s[i+1] = ni
            x = x.expand(new_s)
        n = len(idx.size())
        for i, di in enumerate(x.size()[n:]):
            idx = idx.unsqueeze(i+n)
            new_s = list(idx.size())
            new_s[i+n] = di
            idx = idx.expand(new_s)
        return x.gather(0, idx)
    else:
        raise ValueError('Unkown method')
    
def radius_gaussian(sq_r, sig, eps=1e-9):
    """
    Compute a radius gaussian (gaussian of distance)
    :param sq_r: input radiuses [dn, ..., d1, d0]
    :param sig: extents of gaussians [d1, d0] or [d0] or float
    :return: gaussian of sq_r [dn, ..., d1, d0]
    """
    return torch.exp(-sq_r / (2 * sig**2 + eps))


def build_mlp(n_layers,
              Cin,
              Cmid,
              Cout,
              bias=True,
              norm_type: str = 'batch',
              bn_momentum: float = 0.1,
              activation: nn.Module = nn.LeakyReLU(0.1)):
    """
    Function returning a mini mlp network. The output features are not activated.
    Args:
        n_layers           (int): The number of layers in this mlp.
        Cin                (int): The number of input channels.
        Cmid               (int): The number of hidden channels.
        Cout               (int): The number of output channels.
        final_activation  (bool): Activate output features or not
        norm_type  (str='batch'): type of normalization used in layer ('group', 'batch', 'none')
        bn_momentum (float=0.1): Momentum for batch normalization
        activation   (nn.Module): Activation function. Use None for no activation.
    """

    if n_layers < 2:
        mlp = nn.Linear(Cin, Cout, bias=bias)
    else:
        mlp = nn.Sequential(UnaryBlock(Cin, Cmid, norm_type, bn_momentum, activation))
        for _ in range(n_layers - 2):
            mlp.append(UnaryBlock(Cmid, Cmid, norm_type, bn_momentum, activation))
        mlp.append(nn.Linear(Cmid, Cout, bias=bias))

    return mlp


# ----------------------------------------------------------------------------------------------------------------------
#
#           Complex blocks
#       \********************/
#


class BatchNormBlock(nn.Module):

    def __init__(self,
                 num_channels: int,
                 bn_momentum: float = 0.1):
        """
        Initialize a batch normalization block. If network does not use batch normalization, replace with biases.
        Args:
            in_channels (int): dimension input features
            bn_momentum (float=0.1): Momentum for batch normalization. < 0 to avoid using it.
        """
        super(BatchNormBlock, self).__init__()

        # Define parameters
        self.num_channels = num_channels
        self.bn_momentum = bn_momentum

        if bn_momentum > 0:
            self.batch_norm = nn.BatchNorm1d(num_channels, momentum=bn_momentum)
        else:
            self.bias = nn.Parameter(torch.zeros(num_channels, dtype=torch.float32), requires_grad=True)

        return

    def reset_parameters(self):
        nn.init.zeros_(self.bias)

    def forward(self, x):

        if self.bn_momentum > 0:

            if x.ndim == 2:
                x = x.transpose(0, 1).unsqueeze(0)  # (N, C) -> (B=1, C, N)
                x = self.batch_norm(x)
                x = x.squeeze(0).transpose(0, 1)  # (B=1, C, N) -> (N, C)

            elif x.ndim == 3:
                x = torch.permute(x, (1, 2, 0))  # (N, K, C) -> (K, C, N)
                x = self.batch_norm(x)
                x = torch.permute(x, (2, 0, 1))  # (K, C, N) -> (N, K, C)

            else:
                raise ValueError('Dimension not handled')

            return x

        else:
            return x + self.bias

    def __repr__(self):
        return 'BatchNormBlock(num_C: {:d}, momentum: {:.2f}, only_bias: {:s})'.format(self.num_channels,
                                                                                       self.bn_momentum,
                                                                                       str(self.bn_momentum <= 0))


class GroupNormBlock(nn.Module):

    def __init__(self,
                 num_channels: int,
                 num_groups: int = 32,
                 eps: float = 1e-5, 
                 affine: bool = True):
        """
        Initialize a group normalization block. If network does not use batch normalization, replace with biases.
        Args:
            num_channels (int): dimension input features
            num_groups (float=0.10): Momentum for batch normalization. < 0 to avoid using it.
            eps (float=1e-5): a value added to the denominator for numerical stability.
            affine (bool=True): Should the module have learnable per-channel affine parameters.
        """
        super(GroupNormBlock, self).__init__()

        # Define parameters
        self.num_channels = num_channels
        self.num_groups = num_groups
        
        # Adjust number of groups
        while self.num_groups > 1:
            if num_channels % self.num_groups == 0:
                num_channels_per_group = num_channels // self.num_groups
                if num_channels_per_group >= 8:
                    break
            self.num_groups = self.num_groups // 2

        # Verify that the best number of groups have ben found
        assert self.num_groups != 1, (
            f"Cannot find 'num_groups' in GroupNorm with 'num_channels={num_channels}' automatically. "
            "Please manually specify 'num_groups'."
        )

        # Define layer
        self.norm = nn.GroupNorm(self.num_groups, num_channels, eps=eps, affine=affine)
        
        return

    def reset_parameters(self):
        nn.init.zeros_(self.bias)
         
    def forward(self, x):
       
        if x.ndim == 2:
            x = x.transpose(0, 1).unsqueeze(0)  # (N, C) -> (B=1, C, N)
            x = self.norm(x)
            x = x.squeeze(0).transpose(0, 1)  # (B=1, C, N) -> (N, C)

        elif x.ndim == 3:
            x = torch.permute(x, (1, 2, 0))  # (N, K, C) -> (K, C, N)
            x = self.norm(x)
            x = torch.permute(x, (2, 0, 1))  # (K, C, N) -> (N, K, C)

        else:
            raise ValueError('Dimension not handled')

        return x

    def __repr__(self):
        return 'GroupNormBlock(num_C: {:d}, groups: {:d})'.format(self.in_dim,
                                                                  self.num_groups)


class LayerNormBlock(nn.Module):
    """ 
    LayerNorm on the feature channels. Expects input in the shape (*, N, C)
    Will perform layer norm on the last dimension C
    """
    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()

        self.eps = eps
        self.normalized_shape = (normalized_shape, )

        self.layer_norm = nn.LayerNorm(self.normalized_shape, eps)
    
    def forward(self, x):
        return self.layer_norm(x)


class NormBlock(nn.Module):

    
    def __init__(self,
                 num_channels: int,
                 norm_type: str = 'batch',
                 bn_momentum: float = 0.1):
        """
        Generic norm block able to choose between different types of normalization.
        Args:
            num_channels (int): dimension input features
            norm_type (str='batch'): type of normalization used in layer ('group', 'batch', 'none')
            bn_momentum (float=0.1): Momentum for batch normalization. < 0 to avoid using it.
        """
        super(NormBlock, self).__init__()

        # Define parameters
        self.num_channels = num_channels
        self.norm_type = norm_type
        self.bn_momentum = bn_momentum

        if norm_type == 'none':
            self.norm = BatchNormBlock(num_channels, -1)
        elif norm_type == 'batch':
            self.norm = BatchNormBlock(num_channels, bn_momentum)
        elif norm_type == 'group':
            self.norm = GroupNormBlock(num_channels)
        elif norm_type == 'layer':
            self.norm = LayerNormBlock(num_channels)
        else:
            raise ValueError('Unknown normalization type: {:s}. Must be in (\'group\', \'batch\', \'none\')'.format(norm_type))

        return

    def forward(self, x):
        return self.norm(x)

    def __repr__(self):
        return 'NormBlock(num_C: {:d}, momentum: {:.2f}, norm: {:s})'.format(self.num_channels,
                                                                             self.bn_momentum,
                                                                             self.norm_type)


class UnaryBlock(nn.Module):

    
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 norm_type: str = 'batch',
                 bn_momentum: float = 0.1,
                 activation: nn.Module = nn.LeakyReLU(0.1)):
        """
        Unary block with normalization and activation in pack mode.
        Args:
            in_channels (int): dimension input features
            out_channels (int): dimension input features
            norm_type (str='batch'): type of normalization used in layer ('group', 'batch', 'none')
            bn_momentum (float=0.1): Momentum for batch normalization. < 0 to avoid using it.
            activation (nn.Module|None=nn.LeakyReLU(0.1)): Activation function. Use None for no activation.
        """
        super(UnaryBlock, self).__init__()

        # Define parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm_type = norm_type
        self.bn_momentum = bn_momentum

        # Define modules
        self.mlp = nn.Linear(in_channels, out_channels, bias=False)
        self.activation = activation

        # Batch norm
        self.norm = NormBlock(out_channels, norm_type, bn_momentum)
        return

    def forward(self, x):
        x = self.mlp(x)
        x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x

    def __repr__(self):
        return 'UnaryBlock(in_C: {:d}, out_C: {:d}, norm: {:s})'.format(self.in_channels,
                                                                        self.out_channels,
                                                                        self.norm_type)

########################################################################
# Grid Based Kernel Point initialization
import numpy as np
def getKernelPoints(radius, num_kernel_points):
    if round(num_kernel_points**(1/3)) % 1 == 0:
        npoints = round(num_kernel_points**(1/3))
        xyz = np.linspace(-1, 1, npoints)
        points = np.meshgrid(xyz, xyz, xyz)
        points = [p.flatten() for p in points]
        points = np.vstack(points).T
        points /= 3**(0.5)
        return points*radius
    else:
        assert(False)


