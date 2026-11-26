# UKT_KuroshioDiff_model.py
import os
import sys

sys.path.append(
    os.path.abspath(os.path.join(os.path.abspath(__file__), "..", "..", ".."))
)  # 该文件向上3层，找到项目根目录


from utils import (
    BREAK_FLAG,
    DATA_FLAG,
    CURRENT_DIRECTORY,
    PROJECT_DIRECTORY,
    DATA_01_DIRECTORY,
    CUR_SEP,
    get_path,
)

if DATA_FLAG == 0:
    pass
elif DATA_FLAG == 1:
    pass
elif DATA_FLAG == 2:
    pass

from tqdm import tqdm
import torch.nn as nn
import torch
import os
import scipy.io
import numpy as np
import torch.nn.functional as F
from collections import OrderedDict

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

h_diff = torch.tensor(
    torch.load(
        get_path(DATA_01_DIRECTORY, "UKT", "soda_whole", "tool_data", "h_diff.pt")
    )
)


def anti_pre_v(v, max_min_list):
    v = v * (max_min_list[2] - max_min_list[3]) + max_min_list[3]
    return v

def get_flow_list(v):
    time, height, width, length = v.size()

    flow_list = []
    for t in range(time):
        v_region = torch.zeros((29, 1, 4))
        v_temp = torch.zeros((29, 1, 5))

        for h in range(29):
            v_temp[h] = (v[t][h][37][21:26] + v[t][h][38][21:26]) / 2
            for l in range(4):
                v_region[h][0][l] = (v_temp[h][0][l] + v_temp[h][0][l + 1]) / 2

        v_flow = 0
        for h in range(28):
            v_layer = (v_region[h][0] + v_region[h + 1][0]) / 2
            for idx in range(4):
                v_flow += v_layer[idx] * h_diff[h] * 13000 * 4
        v_flow = torch.IntTensor.item(v_flow)
        flow_list.append(v_flow)
    return flow_list


# 根据参数创建卷积层
def make_layers(stage_param):
    layers = []
    for layer_name, layer_param in stage_param.items():
        if "deconv" in layer_name:
            transposeConv2d = nn.ConvTranspose2d(
                in_channels=layer_param[0],
                out_channels=layer_param[1],
                kernel_size=layer_param[2],
                stride=layer_param[3],
                padding=layer_param[4],
            )
            layers.append((layer_name, transposeConv2d))
            if "relu" in layer_name:
                layers.append(("relu_" + layer_name, nn.ReLU(inplace=True)))
            elif "leaky" in layer_name:
                layers.append(
                    (
                        "leaky_" + layer_name,
                        nn.LeakyReLU(negative_slope=0.2, inplace=True),
                    )
                )
        elif "conv" in layer_name:
            if len(layer_param) == 5:
                conv2d = nn.Conv2d(
                    in_channels=layer_param[0],
                    out_channels=layer_param[1],
                    kernel_size=layer_param[2],
                    stride=layer_param[3],
                    padding=layer_param[4],
                )
            else:
                conv2d = nn.Conv2d(
                    in_channels=layer_param[0],
                    out_channels=layer_param[1],
                    kernel_size=layer_param[2],
                    stride=layer_param[3],
                    padding=layer_param[4],
                    padding_mode=layer_param[5],
                )
            layers.append((layer_name, conv2d))
            if "relu" in layer_name:
                layers.append(("relu_" + layer_name, nn.ReLU(inplace=True)))
            elif "leaky" in layer_name:
                layers.append(
                    (
                        "leaky_" + layer_name,
                        nn.LeakyReLU(negative_slope=0.2, inplace=True),
                    )
                )
        else:
            raise NotImplementedError

    return nn.Sequential(OrderedDict(layers))


class MIM(nn.Module):
    def __init__(self, batch_size, shape, kernel_size, hidden_channel):
        super(MIM, self).__init__()

        self.batch_size = batch_size
        self.shape = shape
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.stride = 1
        self.hidden_channel = hidden_channel
        self._forget_bias = 1.0

        self.conv_h = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel,
                self.hidden_channel * 4,
                kernel_size=kernel_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    4 * self.hidden_channel // 16
                    if (4 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                4 * self.hidden_channel,
            ),
        )
        self.conv_c = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel,
                self.hidden_channel * 3,
                kernel_size=kernel_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    3 * self.hidden_channel // 16
                    if (3 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                3 * self.hidden_channel,
            ),
        )
        self.conv_x = self.conv_h = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel,
                self.hidden_channel * 4,
                kernel_size=kernel_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    4 * self.hidden_channel // 16
                    if (4 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                4 * self.hidden_channel,
            ),
        )

    def forward(self, x, h_t, c_t):

        # 动态确定当前 batch size / device / dtype
        if x is not None:
            cur_batch_size = x.size(0)
            cur_device = x.device
            cur_dtype = x.dtype
        elif h_t is not None:
            cur_batch_size = h_t.size(0)
            cur_device = h_t.device
            cur_dtype = h_t.dtype
        elif c_t is not None:
            cur_batch_size = c_t.size(0)
            cur_device = c_t.device
            cur_dtype = c_t.dtype
        else:
            cur_batch_size = self.batch_size
            cur_device = device
            cur_dtype = torch.float32

        if h_t is None:
            h_t = torch.zeros(
                cur_batch_size,
                self.hidden_channel,
                self.shape[0],
                self.shape[1],
                device=cur_device,
                dtype=cur_dtype,
            )

        if c_t is None:
            c_t = torch.zeros(
                cur_batch_size,
                self.hidden_channel,
                self.shape[0],
                self.shape[1],
                device=cur_device,
                dtype=cur_dtype,
            )

        h_concat = self.conv_h(h_t)
        i_h, g_h, f_h, o_h = torch.split(h_concat, self.hidden_channel, dim=1)

        c_concat = self.conv_c(c_t)
        i_c, f_c, o_c = torch.split(c_concat, self.hidden_channel, dim=1)

        i_ = i_h + i_c
        f_ = f_h + f_c
        g_ = g_h
        o_ = o_h

        if x is not None:
            x_concat = self.conv_x(x)
            i_x, g_x, f_x, o_x = torch.split(x_concat, self.hidden_channel, dim=1)

            i_ = i_ + i_x
            f_ = f_ + f_x
            g_ = g_ + g_x
            o_ = o_ + o_x

        i_ = torch.sigmoid(i_)
        f_ = torch.sigmoid(f_ + self._forget_bias)
        c_new = f_ * c_t + i_ * torch.tanh(g_)

        h_new = torch.sigmoid(o_ + o_c) * torch.tanh(c_new)

        return h_new, c_new


class STLSTMCell(nn.Module):
    def __init__(self, shape, in_channel, hidden_channel, filter_size, stride):
        super(STLSTMCell, self).__init__()

        self.shape = shape
        self.in_channel = in_channel
        self.hidden_channel = hidden_channel
        self.padding = filter_size // 2
        self.stride = stride
        self._forget_bias = 1.0

        self.conv_x = nn.Sequential(
            nn.Conv2d(
                self.in_channel,
                self.hidden_channel * 7,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    7 * self.hidden_channel // 16
                    if (7 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                7 * self.hidden_channel,
            ),
        )
        self.conv_h = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel,
                self.hidden_channel * 4,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    4 * self.hidden_channel // 16
                    if (4 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                4 * self.hidden_channel,
            ),
        )
        self.conv_m = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel,
                self.hidden_channel * 3,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    3 * self.hidden_channel // 16
                    if (3 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                3 * self.hidden_channel,
            ),
        )
        self.conv_o = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel * 2,
                self.hidden_channel,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                self.hidden_channel // 16 if (self.hidden_channel) % 16 == 0 else 1,
                self.hidden_channel,
            ),
        )

        self.conv_last = nn.Conv2d(
            self.hidden_channel * 2,
            self.hidden_channel,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )

    def forward(self, x_t, h_t, c_t, m_t):
        if h_t is None:
            h_t = torch.zeros(
                x_t.size(0), self.hidden_channel, self.shape[0], self.shape[1]
            ).to(device)
        if c_t is None:
            c_t = torch.zeros(
                x_t.size(0), self.hidden_channel, self.shape[0], self.shape[1]
            ).to(device)
        if m_t is None:
            m_t = torch.zeros(
                x_t.size(0), self.hidden_channel, self.shape[0], self.shape[1]
            ).to(device)

        if x_t is None:
            x_t = torch.zeros(
                h_t.size(0), self.in_channel, self.shape[0], self.shape[1]
            ).to(device)

        x_concat = self.conv_x(x_t)
        h_concat = self.conv_h(h_t)
        m_concat = self.conv_m(m_t)
        i_x, f_x, g_x, i_x_prime, f_x_prime, g_x_prime, o_x = torch.split(
            x_concat, self.hidden_channel, dim=1
        )
        i_h, f_h, g_h, o_h = torch.split(h_concat, self.hidden_channel, dim=1)
        i_m, f_m, g_m = torch.split(m_concat, self.hidden_channel, dim=1)

        i_t = torch.sigmoid(i_x + i_h)
        f_t = torch.sigmoid(f_x + f_h + self._forget_bias)
        g_t = torch.tanh(g_x + g_h)

        delta_c = i_t * g_t
        c_new = f_t * c_t + delta_c

        i_t_prime = torch.sigmoid(i_x_prime + i_m)
        f_t_prime = torch.sigmoid(f_x_prime + f_m + self._forget_bias)
        g_t_prime = torch.tanh(g_x_prime + g_m)

        delta_m = i_t_prime * g_t_prime
        m_new = f_t_prime * m_t + delta_m

        mem = torch.cat((c_new, m_new), 1)

        o_t = torch.sigmoid(o_x + o_h + self.conv_o(mem))
        h_new = o_t * torch.tanh(self.conv_last(mem))

        return h_new, c_new, m_new, delta_c, delta_m


class SpatioTemporalLSTMCell(nn.Module):
    def __init__(
        self, batch_size, shape, in_channel, hidden_channel, filter_size, stride
    ):
        super(SpatioTemporalLSTMCell, self).__init__()

        self.shape = shape
        self.batch_size = batch_size

        self.in_channel = in_channel
        self.hidden_channel = hidden_channel
        self.padding = filter_size // 2
        self.stride = stride
        self._forget_bias = 1.0

        self.conv_x = nn.Sequential(
            nn.Conv2d(
                self.in_channel,
                self.hidden_channel * 6,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    6 * self.hidden_channel // 16
                    if (6 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                6 * self.hidden_channel,
            ),
        )
        self.conv_h = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel,
                self.hidden_channel * 3,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    3 * self.hidden_channel // 16
                    if (3 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                3 * self.hidden_channel,
            ),
        )
        self.conv_m = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel,
                self.hidden_channel * 3,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    3 * self.hidden_channel // 16
                    if (3 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                3 * self.hidden_channel,
            ),
        )
        self.conv_o = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel * 2,
                self.hidden_channel,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                self.hidden_channel // 16 if (self.hidden_channel) % 16 == 0 else 1,
                self.hidden_channel,
            ),
        )

        self.conv_last = nn.Conv2d(
            self.hidden_channel * 2,
            self.hidden_channel,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )

        self.conv_h_mim = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel,
                self.hidden_channel * 4,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    4 * self.hidden_channel // 16
                    if (4 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                4 * self.hidden_channel,
            ),
        )
        self.conv_c_mim = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel,
                self.hidden_channel * 3,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    3 * self.hidden_channel // 16
                    if (3 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                3 * self.hidden_channel,
            ),
        )
        self.conv_x_mim = nn.Sequential(
            nn.Conv2d(
                self.hidden_channel,
                self.hidden_channel * 4,
                kernel_size=filter_size,
                stride=self.stride,
                padding=self.padding,
                bias=False,
            ),
            nn.GroupNorm(
                (
                    4 * self.hidden_channel // 16
                    if (4 * self.hidden_channel) % 16 == 0
                    else 1
                ),
                4 * self.hidden_channel,
            ),
        )

    def mim_s(self, x, h_t, c_t):

        # 动态确定当前 batch size / device / dtype
        if x is not None:
            cur_batch_size = x.size(0)
            cur_device = x.device
            cur_dtype = x.dtype
        elif h_t is not None:
            cur_batch_size = h_t.size(0)
            cur_device = h_t.device
            cur_dtype = h_t.dtype
        elif c_t is not None:
            cur_batch_size = c_t.size(0)
            cur_device = c_t.device
            cur_dtype = c_t.dtype
        else:
            cur_batch_size = self.batch_size
            cur_device = device
            cur_dtype = torch.float32

        if h_t is None:
            h_t = torch.zeros(
                cur_batch_size,
                self.hidden_channel,
                self.shape[0],
                self.shape[1],
                device=cur_device,
                dtype=cur_dtype,
            )

        if c_t is None:
            c_t = torch.zeros(
                cur_batch_size,
                self.hidden_channel,
                self.shape[0],
                self.shape[1],
                device=cur_device,
                dtype=cur_dtype,
            )

        h_concat = self.conv_h_mim(h_t)
        i_h, g_h, f_h, o_h = torch.split(h_concat, self.hidden_channel, dim=1)

        c_concat = self.conv_c_mim(c_t)
        i_c, f_c, o_c = torch.split(c_concat, self.hidden_channel, dim=1)

        i_ = i_h + i_c
        f_ = f_h + f_c
        g_ = g_h
        o_ = o_h

        if x is not None:
            x_concat = self.conv_x_mim(x)
            i_x, g_x, f_x, o_x = torch.split(x_concat, self.hidden_channel, dim=1)

            i_ = i_ + i_x
            f_ = f_ + f_x
            g_ = g_ + g_x
            o_ = o_ + o_x

        i_ = torch.sigmoid(i_)
        f_ = torch.sigmoid(f_ + self._forget_bias)
        c_new = f_ * c_t + i_ * torch.tanh(g_)

        h_new = torch.sigmoid(o_ + o_c) * torch.tanh(c_new)

        return h_new, c_new

    def forward(self, x_t, diff_h, h_t, c_t, m_t, convlstm_c):
        if h_t is None:
            h_t = torch.zeros(
                x_t.size(0), self.hidden_channel, self.shape[0], self.shape[1]
            ).to(device)
        if c_t is None:
            c_t = torch.zeros(
                x_t.size(0), self.hidden_channel, self.shape[0], self.shape[1]
            ).to(device)
        if m_t is None:
            m_t = torch.zeros(
                x_t.size(0), self.hidden_channel, self.shape[0], self.shape[1]
            ).to(device)

        if x_t is None:
            x_t = torch.zeros(
                h_t.size(0), self.in_channel, self.shape[0], self.shape[1]
            ).to(device)

        x_concat = self.conv_x(x_t)
        h_concat = self.conv_h(h_t)
        m_concat = self.conv_m(m_t)
        i_x, g_x, i_x_prime, f_x_prime, g_x_prime, o_x = torch.split(
            x_concat, self.hidden_channel, dim=1
        )
        i_h, g_h, o_h = torch.split(h_concat, self.hidden_channel, dim=1)
        i_m, f_m, g_m = torch.split(m_concat, self.hidden_channel, dim=1)

        i_t = torch.sigmoid(i_x + i_h)
        # f_t = torch.sigmoid(f_x + f_h + self._forget_bias)
        g_t = torch.tanh(g_x + g_h)

        c_t, convlstm_c = self.mim_s(diff_h, c_t, convlstm_c)
        delta_c = i_t * g_t
        c_new = c_t + delta_c

        # 与PredRNN相同
        i_t_prime = torch.sigmoid(i_x_prime + i_m)
        f_t_prime = torch.sigmoid(f_x_prime + f_m + self._forget_bias)
        g_t_prime = torch.tanh(g_x_prime + g_m)

        delta_m = i_t_prime * g_t_prime
        m_new = f_t_prime * m_t + delta_m

        mem = torch.cat((c_new, m_new), 1)

        o_t = torch.sigmoid(o_x + o_h + self.conv_o(mem))
        h_new = o_t * torch.tanh(self.conv_last(mem))

        return h_new, c_new, m_new, delta_c, delta_m, convlstm_c


class RNN(nn.Module):
    def __init__(
        self, input_channel, num_layers, num_hidden, params, mim_n_params, input_length
    ):
        super(RNN, self).__init__()

        self.input_channel = input_channel
        self.num_layers = num_layers
        self.num_hidden = num_hidden
        self.input_length = input_length
        cell_list = []
        mim_n_list = []

        for i in range(num_layers):
            cell_list.append(params[i])

        for i in range(num_layers - 1):
            mim_n_list.append(mim_n_params[i])

        self.cell_list = nn.ModuleList(cell_list)
        self.mim_n_list = nn.ModuleList(mim_n_list)
        self.conv_last = nn.Conv2d(
            num_hidden[num_layers - 1],
            self.input_channel,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )

    def forward(self, input_tensor):

        batch_size, time_step, channel, height, width = input_tensor.size()

        outputs = []
        h_t = []
        c_t = []

        h_diff = []
        c_diff = []

        for i in range(self.num_layers):
            h_t.append(None)
            c_t.append(None)
        for i in range(self.num_layers - 1):
            h_diff.append(None)
            c_diff.append(None)

        memory = torch.zeros([batch_size, self.num_hidden[0], height, width]).to(device)

        for t in range(time_step + output_len-1):

            # schedule sampling
            if t < time_step:
                net = input_tensor[:, t]
            else:
                net = x_gen

            preh = h_t[0]
            h_t[0], c_t[0], memory, delta_c, delta_m = self.cell_list[0](
                net, h_t[0], c_t[0], memory
            )

            for i in range(1, self.num_layers):
                if t > 0:
                    if i == 1:
                        h_diff[i - 1], c_diff[i - 1] = self.mim_n_list[i - 1](
                            h_t[i - 1] - preh, h_diff[i - 1], c_diff[i - 1]
                        )
                    else:
                        h_diff[i - 1], c_diff[i - 1] = self.mim_n_list[i - 1](
                            h_diff[i - 2], h_diff[i - 1], c_diff[i - 1]
                        )
                else:
                    self.mim_n_list[i - 1](torch.zeros_like(h_t[i - 1]), None, None)

                preh = h_t[i]
                if i == 1:
                    convlstm_c = None
                h_t[i], c_t[i], memory, delta_c, delta_m, convlstm_c = self.cell_list[
                    i
                ](h_t[i - 1], h_diff[i - 1], h_t[i], c_t[i], memory, convlstm_c)
                # h_t[i], c_t[i], memory, delta_c, delta_m = self.cell_list[i](h_t[i - 1], h_t[i], c_t[i], memory)

            x_gen = self.conv_last(h_t[self.num_layers - 1])
            outputs.append(x_gen)

        output_tensor = torch.stack(outputs, dim=0).permute(1, 0, 2, 3, 4).contiguous()
        return output_tensor


batch_size = 1
channel_var = [48, 4]

epoch_num = 500
input_len = 12
output_len = 12
# decouple_beta = 0.1

pre_params = [
    OrderedDict({"conv1_leaky_1_v2": [39 * 4 + 1, 39 * 4 + 1, 2, 1, (2, 4), "reflect"]}),
    OrderedDict(
        {
            "conv2_leaky_1_v2": [
                39 * 4 + 1,
                channel_var[0] * 4 + channel_var[1],
                5,
                2,
                2,
                "reflect",
            ]
        }
    ),
]

hidden_var = [[64, 64, 64, 64], [8, 8, 8, 8]]

mim_n_params_3d_u = [
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][1],
    ),
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][2],
    ),
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][3],
    ),
]
mim_n_params_3d_v = [
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][1],
    ),
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][2],
    ),
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][3],
    ),
]
mim_n_params_3d_temp = [
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][1],
    ),
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][2],
    ),
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][3],
    ),
]
mim_n_params_3d_salt = [
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][1],
    ),
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][2],
    ),
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[0][3],
    ),
]

mim_n_params_2d = [
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[1][1],
    ),
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[1][2],
    ),
    MIM(
        batch_size=batch_size,
        shape=(32, 56),
        kernel_size=5,
        hidden_channel=hidden_var[1][3],
    ),
]
"""mim_n_params_2dx = [
    MIM(batch_size=batch_size, shape=(32, 56), kernel_size=5, hidden_channel=hidden_var[1][1]),
    MIM(batch_size=batch_size, shape=(32, 56), kernel_size=5, hidden_channel=hidden_var[1][2]),
    MIM(batch_size=batch_size, shape=(32, 56), kernel_size=5, hidden_channel=hidden_var[1][3])
]
mim_n_params_2dy = [
    MIM(batch_size=batch_size, shape=(32, 56), kernel_size=5, hidden_channel=hidden_var[1][1]),
    MIM(batch_size=batch_size, shape=(32, 56), kernel_size=5, hidden_channel=hidden_var[1][2]),
    MIM(batch_size=batch_size, shape=(32, 56), kernel_size=5, hidden_channel=hidden_var[1][3])
]"""


st_cell_params_3d_u = [
    STLSTMCell(
        shape=(32, 56),
        in_channel=channel_var[0],
        hidden_channel=hidden_var[0][0],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][0],
        hidden_channel=hidden_var[0][1],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][1],
        hidden_channel=hidden_var[0][2],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][2],
        hidden_channel=hidden_var[0][3],
        filter_size=5,
        stride=1,
    ),
]
st_cell_params_3d_v = [
    STLSTMCell(
        shape=(32, 56),
        in_channel=channel_var[0],
        hidden_channel=hidden_var[0][0],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][0],
        hidden_channel=hidden_var[0][1],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][1],
        hidden_channel=hidden_var[0][2],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][2],
        hidden_channel=hidden_var[0][3],
        filter_size=5,
        stride=1,
    ),
]
st_cell_params_3d_temp = [
    STLSTMCell(
        shape=(32, 56),
        in_channel=channel_var[0],
        hidden_channel=hidden_var[0][0],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][0],
        hidden_channel=hidden_var[0][1],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][1],
        hidden_channel=hidden_var[0][2],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][2],
        hidden_channel=hidden_var[0][3],
        filter_size=5,
        stride=1,
    ),
]
st_cell_params_3d_salt = [
    STLSTMCell(
        shape=(32, 56),
        in_channel=channel_var[0],
        hidden_channel=hidden_var[0][0],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][0],
        hidden_channel=hidden_var[0][1],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][1],
        hidden_channel=hidden_var[0][2],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[0][2],
        hidden_channel=hidden_var[0][3],
        filter_size=5,
        stride=1,
    ),
]

st_cell_params_2d = [
    STLSTMCell(
        shape=(32, 56),
        in_channel=channel_var[1],
        hidden_channel=hidden_var[1][0],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[1][0],
        hidden_channel=hidden_var[1][1],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[1][1],
        hidden_channel=hidden_var[1][2],
        filter_size=5,
        stride=1,
    ),
    SpatioTemporalLSTMCell(
        batch_size,
        shape=(32, 56),
        in_channel=hidden_var[1][2],
        hidden_channel=hidden_var[1][3],
        filter_size=5,
        stride=1,
    ),
]

"""st_cell_params_2dx = [
    STLSTMCell(shape=(32, 56), in_channel=channel_var[1], hidden_channel=hidden_var[1][0], filter_size=5, stride=1),
    SpatioTemporalLSTMCell(batch_size, shape=(32, 56), in_channel=hidden_var[1][0], hidden_channel=hidden_var[1][1], filter_size=5, stride=1),
    SpatioTemporalLSTMCell(batch_size, shape=(32, 56), in_channel=hidden_var[1][1], hidden_channel=hidden_var[1][2], filter_size=5, stride=1),
    SpatioTemporalLSTMCell(batch_size, shape=(32, 56), in_channel=hidden_var[1][2], hidden_channel=hidden_var[1][3], filter_size=5, stride=1)
]
st_cell_params_2dy = [
    STLSTMCell(shape=(32, 56), in_channel=channel_var[1], hidden_channel=hidden_var[1][0], filter_size=5, stride=1),
    SpatioTemporalLSTMCell(batch_size, shape=(32, 56), in_channel=hidden_var[1][0], hidden_channel=hidden_var[1][1], filter_size=5, stride=1),
    SpatioTemporalLSTMCell(batch_size, shape=(32, 56), in_channel=hidden_var[1][1], hidden_channel=hidden_var[1][2], filter_size=5, stride=1),
    SpatioTemporalLSTMCell(batch_size, shape=(32, 56), in_channel=hidden_var[1][2], hidden_channel=hidden_var[1][3], filter_size=5, stride=1)
]"""

after_params = [
    OrderedDict(
        {"deconv1_leaky_1": [channel_var[0] * 4 + channel_var[1], 39 * 4 + 1, 4, 2, 1]}
    ),
    OrderedDict({"conv2_leaky_1": [39 * 4 + 1, 39 * 4 + 1, (4, 8), 1, 0, "reflect"]}),
]


class JointModel(nn.Module):
    def __init__(self, rnn1, rnn2, rnn3, rnn4, rnn5, map, pre_params, after_params):
        super().__init__()

        self.rnn1 = rnn1
        self.rnn2 = rnn2
        self.rnn3 = rnn3
        self.rnn4 = rnn4
        self.rnn5 = rnn5
        """self.rnn6 = rnn6
        self.rnn7 = rnn7"""

        self.map = map

        for index, subnet in enumerate(pre_params, 1):
            # 设置层数变量
            setattr(self, "pre_subnet" + str(index), make_layers(subnet))
        for index, subnet in enumerate(after_params, 1):
            # 设置层数变量
            setattr(self, "after_subnet" + str(index), make_layers(subnet))

        self.activate = nn.Sigmoid()

    def forward(self, input_tensor, input_len):
        input_tensor = input_tensor.to(device)

        batch_size, time_step, input_channel, length, width = input_tensor.size()
        input_tensor = torch.reshape(input_tensor, (-1, input_channel, length, width))
        input_tensor = self.pre_subnet2(self.pre_subnet1(input_tensor))
        input_tensor = torch.reshape(
            input_tensor,
            (
                batch_size,
                time_step,
                input_tensor.size(1),
                input_tensor.size(2),
                input_tensor.size(3),
            ),
        )

        input_u, input_v, input_temp, input_salt, input_ssh = torch.split(
            input_tensor, channel_var[0], dim=2
        )

        output_u = self.rnn1(input_u)
        output_v = self.rnn2(input_v)
        output_temp = self.rnn3(input_temp)
        output_salt = self.rnn4(input_salt)
        output_ssh = self.rnn5(input_ssh)
        """output_taux = self.rnn6(input_taux)
        output_tauy = self.rnn7(input_tauy)"""

        joint_var = torch.cat(
            (output_u, output_v, output_temp, output_salt, output_ssh), 2
        )

        batch_size, time_step, input_channel, length, width = joint_var.size()
        output_tensor = torch.reshape(joint_var, (-1, input_channel, length, width))
        output_tensor = self.after_subnet2(self.after_subnet1(output_tensor))
        output_tensor = torch.reshape(
            output_tensor,
            (
                batch_size,
                time_step,
                output_tensor.size(1),
                output_tensor.size(2),
                output_tensor.size(3),
            ),
        )
        output_tensor = self.activate(output_tensor).double()

        # ！！！！！！！！！！输出时陆地数据置零！！！！！！！！！！
        for b in range(batch_size):
            for t in range(time_step):
                output_tensor[b][t][:39] = torch.where(
                    self.map[:39] == 0, self.map[:39], output_tensor[b][t][:39]
                )
                output_tensor[b][t][39:78] = torch.where(
                    self.map[:39] == 0, self.map[:39], output_tensor[b][t][39:78]
                )
                output_tensor[b][t][78:117] = torch.where(
                    self.map[:39] == 0, self.map[:39], output_tensor[b][t][78:117]
                )
                output_tensor[b][t][117:156] = torch.where(
                    self.map[:39] == 0, self.map[:39], output_tensor[b][t][117:156]
                )
                output_tensor[b][t][156] = torch.where(
                    self.map[0] == 0, self.map[0], output_tensor[b][t][156]
                )

        return output_tensor.float()

    @torch.no_grad()
    def forecast_y_base(
        self,
        input_tensor,
        history_len=None,
        forecast_len=None,
    ):
        """
        在线训练专用的确定性预报接口。

        数值路径与原JointModel.forward完全一致，
        只在forward完成后截取最后forecast_len步，
        因此不会改变旧UKT预报定义。
        """
        if history_len is None:
            history_len = int(input_len)
        else:
            history_len = int(history_len)

        if forecast_len is None:
            forecast_len = int(output_len)
        else:
            forecast_len = int(forecast_len)

        output_all = self.forward(
            input_tensor,
            history_len,
        )

        if output_all.ndim != 5:
            raise RuntimeError(
                "old UKT output should be [B,T,C,H,W], "
                f"got {tuple(output_all.shape)}"
            )

        if int(output_all.size(1)) < forecast_len:
            raise RuntimeError(
                "old UKT output time length is shorter than "
                f"forecast_len: {int(output_all.size(1))} "
                f"< {forecast_len}"
            )

        return output_all[
            :, -forecast_len:
        ].contiguous().float()

    @torch.no_grad()
    def forecast_y_base_and_h_base(
        self,
        input_tensor,
        history_len=None,
        forecast_len=None,
    ):
        """
        V30: 一次冻结旧UKT前向，同时生成物理预报和隐藏状态。

        返回:
            y_base: [B,12,157,61,105]
            h_base: [B,12,196,32,56]

        不修改旧UKT权重，不进行重复的RNN预测。
        """
        if history_len is None:
            history_len = int(input_len)
        else:
            history_len = int(history_len)

        if forecast_len is None:
            forecast_len = int(output_len)
        else:
            forecast_len = int(forecast_len)

        if forecast_len != int(output_len):
            raise ValueError(
                "forecast_len must match old UKT output_len, "
                f"got {forecast_len} vs {output_len}"
            )

        h_base = self.forward_condition(
            input_tensor=input_tensor,
            input_len=history_len,
            return_output_len=True,
        )

        if tuple(h_base.shape[1:]) != (
            forecast_len,
            196,
            32,
            56,
        ):
            raise RuntimeError(
                "H_base shape mismatch: "
                f"got {tuple(h_base.shape)}"
            )

        y_base = self.decode_from_joint(
            joint_var=h_base,
            apply_sigmoid=True,
            apply_land_mask=True,
        )

        if tuple(y_base.shape[1:]) != (
            forecast_len,
            157,
            61,
            105,
        ):
            raise RuntimeError(
                "y_base shape mismatch: "
                f"got {tuple(y_base.shape)}"
            )

        if not torch.isfinite(h_base).all():
            raise RuntimeError(
                "H_base contains NaN or Inf"
            )

        if not torch.isfinite(y_base).all():
            raise RuntimeError(
                "y_base contains NaN or Inf"
            )

        return (
            y_base.detach().float(),
            h_base.detach().float(),
        )

    def forecast_joint_all(self, input_tensor, history_len=None, forecast_len=None):
        """一次可微UKT前向，同时返回完整23帧、12帧预报与12帧隐表示。"""
        if history_len is None:
            history_len = int(input_len)
        if forecast_len is None:
            forecast_len = int(output_len)
        if int(history_len) != 12 or int(forecast_len) != 12:
            raise ValueError("RFV_Vonly_32_joint requires 12->12")

        joint_all = self.forward_condition(
            input_tensor=input_tensor,
            input_len=history_len,
            return_output_len=False,
        )
        pred_all = self.decode_from_joint(
            joint_var=joint_all,
            apply_sigmoid=True,
            apply_land_mask=True,
        )
        y_base = pred_all[:, -forecast_len:]
        h_base = joint_all[:, -forecast_len:]
        if tuple(pred_all.shape[1:]) != (23, 157, 61, 105):
            raise RuntimeError(f"old UKT 23-frame mismatch: {tuple(pred_all.shape)}")
        if tuple(h_base.shape[1:]) != (12, 196, 32, 56):
            raise RuntimeError(f"H_base mismatch: {tuple(h_base.shape)}")
        return pred_all, y_base, h_base

    def forward_condition(self, input_tensor, input_len=None, return_output_len=True):
        """
        UKT-KuroshioDiff 使用的条件编码 forward。

        它和原 JointModel.forward() 的前半部分基本一致：
            input -> pre_subnet1/2 -> split -> rnn1~rnn5 -> concat -> after_subnet1

        但不再经过：
            after_subnet2
            Sigmoid
            land mask

        返回的是提供给扩散模型的 UKT 隐表示 H_UKT。
        """

        input_tensor = input_tensor.to(device)

        batch_size, time_step, input_channel, length, width = input_tensor.size()

        # V-only: 共享编码器冻结，避免建立无用反向计算图。
        input_tensor = torch.reshape(input_tensor, (-1, input_channel, length, width))
        if getattr(self, "v_branch_finetune_only", False):
            with torch.no_grad():
                input_tensor = self.pre_subnet2(self.pre_subnet1(input_tensor))
        else:
            input_tensor = self.pre_subnet2(self.pre_subnet1(input_tensor))
        input_tensor = torch.reshape(
            input_tensor,
            (
                batch_size,
                time_step,
                input_tensor.size(1),
                input_tensor.size(2),
                input_tensor.size(3),
            ),
        )

        # 2. 按变量拆分：u / v / temp / salt / ssh
        input_u, input_v, input_temp, input_salt, input_ssh = torch.split(
            input_tensor, channel_var[0], dim=2
        )

        # V-only: 四条非目标分支只做推理；rnn2保留完整梯度路径。
        if getattr(self, "v_branch_finetune_only", False):
            with torch.no_grad():
                output_u = self.rnn1(input_u)
                output_temp = self.rnn3(input_temp)
                output_salt = self.rnn4(input_salt)
                output_ssh = self.rnn5(input_ssh)
            output_v = self.rnn2(input_v)
        else:
            output_u = self.rnn1(input_u)
            output_v = self.rnn2(input_v)
            output_temp = self.rnn3(input_temp)
            output_salt = self.rnn4(input_salt)
            output_ssh = self.rnn5(input_ssh)

        # 4. 拼接多变量隐特征
        joint_var = torch.cat(
            (output_u, output_v, output_temp, output_salt, output_ssh), dim=2
        )

        # 5. 直接返回 UKT 主干时空隐特征 joint_var
        # joint_var shape:
        #   [B, input_len + output_len - 1, 196, 32, 56]
        #
        # 其中 196 = 48 * 4 + 4:
        #   u/v/temp/salt 各 48 通道
        #   ssh 4 通道
        #
        # 注意：
        #   这里不再经过 after_subnet1 / after_subnet2。
        #   扩散模型内部会用 condition preprocessing head 处理 joint_var。
        if return_output_len:
            joint_var = joint_var[:, -output_len:]

        return joint_var.float()



    def decode_from_joint(self, joint_var, apply_sigmoid=True, apply_land_mask=True):
        """
        单独调用旧 UKT 输出层。

        输入:
            joint_var: [B, T, 196, 32, 56]

        输出:
            output_tensor: [B, T, 157, 61, 105]

        作用:
            允许外部先得到 joint map，
            然后对 joint map 做扰动，
            再单独调用旧输出层解码成完整未来场。
        """

        joint_var = joint_var.to(device)

        batch_size, time_step, input_channel, length, width = joint_var.size()

        output_tensor = torch.reshape(
            joint_var,
            (-1, input_channel, length, width),
        )

        output_tensor = self.after_subnet2(self.after_subnet1(output_tensor))

        output_tensor = torch.reshape(
            output_tensor,
            (
                batch_size,
                time_step,
                output_tensor.size(1),
                output_tensor.size(2),
                output_tensor.size(3),
            ),
        )

        if apply_sigmoid:
            output_tensor = self.activate(output_tensor)
        else:
            output_tensor = output_tensor.float()

        if apply_land_mask:
            map_tensor = self.map.to(
                device=output_tensor.device,
                dtype=output_tensor.dtype,
            )

            mask_157 = torch.cat(
                [map_tensor[:39]] * 4 + [map_tensor[0:1]],
                dim=0,
            ).view(1, 1, 157, 61, 105)
            output_tensor = torch.where(
                mask_157 == 0,
                mask_157,
                output_tensor,
            )

        return output_tensor.float()

# =============================================================================
# RFV_Vonly_23: V-residual conditional diffusion
# =============================================================================
#
# 当前版本是单一 conditional diffusion model，不是 CVAE。
#
# 任务定义:
#   condition 1:
#       y_base
#       frozen old UKT 的未来12步完整确定性预报场。
#       [B, 12, 157, 61, 105]
#
#   condition 2:
#       x_hist
#       完整12步真实历史场。
#       [B, 12, 157, 61, 105]
#
#       x_hist先将T和C合并：
#           [B,12,157,H,W]
#           -> [B,1884,H,W]
#
#       再经过单层1x1 Conv2D + SiLU得到：
#           history_context
#           [B,C_hist,H,W]
#
#       history_context只形成一个动态历史摘要，
#       再沿未来12个forecast lead广播。
#
#   diffusion object:
#       residual_norm_v
#       仅V通道39:78的标准化物理残差。
#       [B, 12, 39, 61, 105]
#
#   target distribution:
#       p(residual_norm_v | y_base, x_hist)
#
# 训练:
#   x0 = residual_norm_v
#   noise ~ N(0, I)
#   t ~ Uniform(0, T-1)
#   x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
#   model(x_t, t, y_base, x_hist) -> v_hat
#   target = standard v-target
#
# 条件融合:
#   noisy V residual
#       -> residual_projection
#
#   concat[y_base, broadcast(history_context)]
#       -> condition_projection
#
#   residual_feature
#       + condition_feature
#       + learnable lead_embedding
#       -> existing joint 12-lead 3D U-Net
#
# 不增加独立forecast encoder、lead-specific history encoder、
# C0/C3、多尺度condition branch、trajectory exposure或CFG；
# 不对模型输出和生成residual进行clip/clamp/post-hoc rescale。
# =============================================================================

def _rfv1_group_count(ch, prefer_groups=8):
    ch = int(ch)
    prefer_groups = int(prefer_groups)

    if ch <= 0:
        raise ValueError(f"invalid channel number: {ch}")

    if ch % prefer_groups == 0:
        return prefer_groups

    return 1



def _rfv1_check_btchw(x, name, field_channels):
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be torch.Tensor, got {type(x)}")

    if x.ndim != 5:
        raise ValueError(
            f"{name} should be [B,T,C,H,W], got {tuple(x.shape)}"
        )

    if x.size(2) != int(field_channels):
        raise ValueError(
            f"{name} channel mismatch: expected C={field_channels}, "
            f"got shape={tuple(x.shape)}"
        )


def _rfv1_check_bchw(x, name, field_channels):
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be torch.Tensor, got {type(x)}")

    if x.ndim != 4:
        raise ValueError(
            f"{name} should be [B,C,H,W], got {tuple(x.shape)}"
        )

    if x.size(1) != int(field_channels):
        raise ValueError(
            f"{name} channel mismatch: expected C={field_channels}, "
            f"got shape={tuple(x.shape)}"
        )



def _rfv1_btchw_to_bcthw(x):
    return x.permute(0, 2, 1, 3, 4).contiguous()



def _rfv1_bcthw_to_btchw(x):
    return x.permute(0, 2, 1, 3, 4).contiguous()


class RFV1SinusoidalTimeEmbedding(nn.Module):
    """
    扩散 timestep 的 sinusoidal embedding。

    输入:
        t: [B]

    输出:
        emb: [B, dim]
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t):
        if t.ndim != 1:
            raise ValueError(f"t should be [B], got {tuple(t.shape)}")

        half_dim = self.dim // 2
        if half_dim <= 0:
            raise ValueError(f"time embedding dim too small: {self.dim}")

        if half_dim == 1:
            freq = torch.ones(1, device=t.device, dtype=torch.float32)
        else:
            freq = torch.exp(
                torch.arange(half_dim, device=t.device, dtype=torch.float32)
                * (-np.log(10000.0) / float(half_dim - 1))
            )

        args = t.float().unsqueeze(1) * freq.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))

        return emb


class RFV1TimeMLP(nn.Module):
    """
    把 sinusoidal time embedding 映射成 ResBlock 使用的时间条件。
    """
    def __init__(self, time_dim):
        super().__init__()
        self.time_dim = int(time_dim)
        self.net = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim * 4),
            nn.SiLU(),
            nn.Linear(self.time_dim * 4, self.time_dim),
        )

    def forward(self, t_emb):
        return self.net(t_emb)



class RFV1TimeResBlock3D(nn.Module):
    """
    带 timestep 条件的 3D ResBlock。

    用途:
        residual_t 编码器、bottleneck、decoder。

    输入:
        x:     [B, C, T, H, W]
        t_emb: [B, time_dim]

    输出:
        [B, out_ch, T, H, W]
    """
    def __init__(self, in_ch, out_ch, time_dim, groups=8, dropout=0.0):
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.time_dim = int(time_dim)

        self.norm1 = nn.GroupNorm(
            _rfv1_group_count(self.in_ch, groups),
            self.in_ch,
        )
        self.conv1 = nn.Conv3d(
            self.in_ch,
            self.out_ch,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.time_proj = nn.Linear(self.time_dim, self.out_ch)

        self.norm2 = nn.GroupNorm(
            _rfv1_group_count(self.out_ch, groups),
            self.out_ch,
        )
        self.dropout = nn.Dropout3d(float(dropout)) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv3d(
            self.out_ch,
            self.out_ch,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        if self.in_ch == self.out_ch:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv3d(self.in_ch, self.out_ch, kernel_size=1)

    def forward(self, x, t_emb):
        if t_emb.ndim != 2:
            raise ValueError(f"t_emb should be [B,time_dim], got {tuple(t_emb.shape)}")

        h = self.conv1(F.silu(self.norm1(x)))

        t_add = self.time_proj(t_emb).to(dtype=h.dtype)
        t_add = t_add.view(t_add.size(0), t_add.size(1), 1, 1, 1)
        h = h + t_add

        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class RFV1SpatialSelfAttention3D(nn.Module):
    """
    bottleneck 空间自注意力。

    只在每个 forecast lead 的 H*W token 上做 attention，
    不做全 T*H*W attention，避免显存爆炸。
    """
    def __init__(self, channels, num_heads=8, groups=8):
        super().__init__()
        self.channels = int(channels)
        self.num_heads = int(num_heads)

        if self.channels % self.num_heads != 0:
            # 自动降级，避免小通道设置时报错。
            self.num_heads = 1

        self.norm = nn.GroupNorm(
            _rfv1_group_count(self.channels, groups),
            self.channels,
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=self.channels,
            num_heads=self.num_heads,
            batch_first=True,
        )
        self.proj = nn.Linear(self.channels, self.channels)

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError(f"x should be [B,C,T,H,W], got {tuple(x.shape)}")

        residual = x
        b, c, t, h, w = x.shape

        x = self.norm(x)
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        x = x.reshape(b * t, h * w, c)

        x_attn, _ = self.attn(x, x, x, need_weights=False)
        x_attn = self.proj(x_attn)

        x_attn = x_attn.reshape(b, t, h, w, c)
        x_attn = x_attn.permute(0, 4, 1, 2, 3).contiguous()

        return residual + x_attn


class RFV1TemporalSelfAttention3D(nn.Module):
    """
    V30瓶颈时间自注意力。

    输入/输出:
        [B,C,T,H,W]

    对每个空间位置，独立在全部12个Lead之间
    执行多头自注意力，不做全时空注意力。
    """
    def __init__(self, channels, num_heads=8, groups=8):
        super().__init__()

        self.channels = int(channels)
        self.num_heads = int(num_heads)

        if self.channels % self.num_heads != 0:
            raise ValueError(
                "Temporal attention channels must be "
                "divisible by num_heads: "
                f"{self.channels}/{self.num_heads}"
            )

        self.norm = nn.GroupNorm(
            _rfv1_group_count(self.channels, groups),
            self.channels,
        )

        self.attn = nn.MultiheadAttention(
            embed_dim=self.channels,
            num_heads=self.num_heads,
            batch_first=True,
        )

        self.proj = nn.Linear(
            self.channels,
            self.channels,
        )

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError(
                f"Expected [B,C,T,H,W], got {tuple(x.shape)}"
            )

        residual = x
        b, c, t, h, w = x.shape

        x = self.norm(x)

        # [B,C,T,H,W] -> [B*H*W,T,C]
        x = (
            x.permute(0, 3, 4, 2, 1)
            .contiguous()
            .reshape(b * h * w, t, c)
        )

        x_attn, _ = self.attn(
            x,
            x,
            x,
            need_weights=False,
        )

        x_attn = self.proj(x_attn)

        # [B*H*W,T,C] -> [B,C,T,H,W]
        x_attn = (
            x_attn.reshape(b, h, w, t, c)
            .permute(0, 4, 3, 1, 2)
            .contiguous()
        )

        return residual + x_attn


class RFV1Downsample3D(nn.Module):
    """
    只下采样空间 H/W，不下采样 lead-time T。
    """
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv3d(
            int(channels),
            int(channels),
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

    def forward(self, x):
        return self.conv(x)






class RFV1ResidualEncoder3D(nn.Module):
    """
    V23 direct-conditional 3D U-Net encoder。

    输入:
        residual_t_3d:
            [B,39,12,H,W]

        y_base_3d:
            [B,157,12,H,W]

        history_context_3d:
            [B,C_hist,12,H,W]
            完整12步x_hist经过1x1 Conv2D压缩得到的单个动态摘要，
            再沿未来lead广播。

        t_emb:
            [B,time_dim]

    V23输入融合:
        residual_t_3d
            -> residual_projection

        concat[y_base_3d, history_context_3d]
            -> condition_projection

        f0 = residual_feature
             + condition_feature
             + lead_embedding

        -> 原有joint_stem/encoder/body。

    不增加额外forecast encoder、lead-specific history encoder、
    C0/C3、多尺度condition branch或复杂attention。
    时间维T=12始终保留，只对H/W做空间下采样。
    """
    def __init__(
        self,
        condition_channels=157,
        hidden_context_channels=64,
        residual_channels=39,
        base_channels=64,
        future_len=12,
        time_dim=256,
        groups=8,
        dropout=0.0,
    ):
        super().__init__()

        self.condition_channels = int(condition_channels)
        self.hidden_context_channels = int(hidden_context_channels)
        self.residual_channels = int(residual_channels)
        self.base_channels = int(base_channels)
        self.future_len = int(future_len)
        self.time_dim = int(time_dim)

        self.residual_projection = nn.Conv3d(
            self.residual_channels,
            self.base_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.condition_projection = nn.Conv3d(
            self.condition_channels
            + self.hidden_context_channels,
            self.base_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.lead_embedding = nn.Parameter(
            torch.empty(
                1,
                self.base_channels,
                self.future_len,
                1,
                1,
            )
        )

        nn.init.normal_(
            self.lead_embedding,
            mean=0.0,
            std=0.02,
        )

        self.joint_stem = RFV1TimeResBlock3D(
            self.base_channels,
            self.base_channels,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

        self.down1 = RFV1Downsample3D(
            self.base_channels
        )

        self.enc1 = RFV1TimeResBlock3D(
            self.base_channels,
            self.base_channels * 2,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

        self.down2 = RFV1Downsample3D(
            self.base_channels * 2
        )

        self.enc2 = RFV1TimeResBlock3D(
            self.base_channels * 2,
            self.base_channels * 4,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

        self.down3 = RFV1Downsample3D(
            self.base_channels * 4
        )

        self.enc3 = RFV1TimeResBlock3D(
            self.base_channels * 4,
            self.base_channels * 4,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

        self.body = RFV1TimeResBlock3D(
            self.base_channels * 4,
            self.base_channels * 4,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

    def forward(
        self,
        residual_t_3d,
        y_base_3d,
        history_feature_3d,
        t_emb,
    ):
        if residual_t_3d.ndim != 5:
            raise ValueError(
                "residual_t_3d should be [B,C,T,H,W], "
                f"got {tuple(residual_t_3d.shape)}"
            )

        if y_base_3d.ndim != 5:
            raise ValueError(
                "y_base_3d should be [B,C,T,H,W], "
                f"got {tuple(y_base_3d.shape)}"
            )

        if history_feature_3d.ndim != 5:
            raise ValueError(
                "history_feature_3d should be [B,C,T,H,W], "
                f"got {tuple(history_feature_3d.shape)}"
            )

        if int(residual_t_3d.size(1)) != self.residual_channels:
            raise ValueError(
                "V residual_t_3d channel mismatch: "
                f"expected={self.residual_channels}, "
                f"got={int(residual_t_3d.size(1))}"
            )

        if int(y_base_3d.size(1)) != self.condition_channels:
            raise ValueError(
                "y_base_3d channel mismatch: "
                f"expected={self.condition_channels}, "
                f"got={int(y_base_3d.size(1))}"
            )

        if (
            int(history_feature_3d.size(1))
            != self.hidden_context_channels
        ):
            raise ValueError(
                "history_feature_3d channel mismatch: "
                f"expected={self.hidden_context_channels}, "
                f"got={int(history_feature_3d.size(1))}"
            )

        if (
            residual_t_3d.size(0) != y_base_3d.size(0)
            or residual_t_3d.size(0) != history_feature_3d.size(0)
            or residual_t_3d.shape[2:] != y_base_3d.shape[2:]
            or residual_t_3d.shape[2:] != history_feature_3d.shape[2:]
        ):
            raise ValueError(
                "residual/y_base/history_feature shape mismatch: "
                f"residual={tuple(residual_t_3d.shape)}, "
                f"y_base={tuple(y_base_3d.shape)}, "
                f"history_feature={tuple(history_feature_3d.shape)}"
            )

        if int(residual_t_3d.size(2)) != self.future_len:
            raise ValueError(
                "RFV_Vonly_23 joint U-Net requires "
                f"future_len={self.future_len}, "
                f"got T={int(residual_t_3d.size(2))}"
            )

        residual_feature = self.residual_projection(
            residual_t_3d
        )

        condition_input = torch.cat(
            [
                y_base_3d,
                history_feature_3d,
            ],
            dim=1,
        )

        condition_feature = self.condition_projection(
            condition_input
        )

        f0 = (
            residual_feature
            + condition_feature
            + self.lead_embedding.to(
                device=residual_feature.device,
                dtype=residual_feature.dtype,
            )
        )

        f0 = self.joint_stem(
            f0,
            t_emb,
        )

        x = self.down1(f0)

        f1 = self.enc1(
            x,
            t_emb,
        )

        x = self.down2(f1)

        f2 = self.enc2(
            x,
            t_emb,
        )

        x = self.down3(f2)

        x = self.enc3(
            x,
            t_emb,
        )

        f3 = self.body(
            x,
            t_emb,
        )

        return {
            "f0": f0,
            "f1": f1,
            "f2": f2,
            "f3": f3,
        }
class RFV1VAEStyleUpBlock3D(nn.Module):
    """
    标准 U-Net 风格 decoder 上采样块。

    输入:
        x:
            当前低分辨率特征。

        res_skip:
            已经条件化的 residual encoder skip。

        t_emb:
            diffusion timestep embedding。
    """
    def __init__(
        self,
        in_ch,
        res_skip_ch,
        out_ch,
        time_dim,
        groups=8,
        dropout=0.0,
    ):
        super().__init__()

        self.in_ch = int(in_ch)
        self.res_skip_ch = int(
            res_skip_ch
        )
        self.out_ch = int(out_ch)

        self.pre = nn.Conv3d(
            self.in_ch,
            self.out_ch,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.block = RFV1TimeResBlock3D(
            self.out_ch
            + self.res_skip_ch,
            self.out_ch,
            time_dim=time_dim,
            groups=groups,
            dropout=dropout,
        )

    def forward(
        self,
        x,
        res_skip,
        t_emb,
    ):
        target_size = res_skip.shape[2:]

        if x.shape[2:] != target_size:
            x = F.interpolate(
                x,
                size=target_size,
                mode="trilinear",
                align_corners=False,
            )

        x = self.pre(x)

        x = torch.cat(
            [
                x,
                res_skip,
            ],
            dim=1,
        )

        return self.block(
            x,
            t_emb,
        )


class RFV1FieldResidualVAEStyleDenoiser(nn.Module):
    """
    V23 V-only conditional 3D U-Net denoiser。

    输入:
        residual_t: [B,12,39,H,W]
        t:          [B]
        y_base:     [B,12,157,H,W]
        x_hist:     [B,12,157,H,W]

    历史条件:
        x_hist
        -> reshape(T*C)
        -> single 1x1 Conv2D
        -> SiLU
        -> history_context [B,C_hist,H,W]
        -> broadcast over 12 future leads。

    输入融合:
        residual_t -> residual_projection
        concat[y_base, history_context] -> condition_projection
        两条浅层投影相加，再加lead embedding。

    后续joint 12-lead 3D U-Net主体保持V22不变。
    """
    def __init__(
        self,
        condition_channels=157,
        history_len=12,
        residual_channels=39,
        base_channels=64,
        time_dim=256,
        groups=8,
        dropout=0.0,
        use_mid_attention=True,
        use_temporal_mid_attention=True,
        out_init_std=1e-4,
    ):
        super().__init__()

        self.condition_channels = int(condition_channels)
        self.history_len = int(history_len)
        self.residual_channels = int(residual_channels)
        self.base_channels = int(base_channels)

        # 完整历史压缩通道与U-Net基础通道数一致。
        self.hidden_context_channels = self.base_channels

        self.time_dim = int(time_dim)
        self.use_mid_attention = bool(use_mid_attention)
        self.use_temporal_mid_attention = bool(
            use_temporal_mid_attention
        )
        self.future_len = 12

        if self.condition_channels != 157:
            raise ValueError(
                "V30 requires condition_channels=157, "
                f"got {self.condition_channels}"
            )

        if self.history_len != 12:
            raise ValueError(
                "Full-history diffusion requires history_len=12, "
                f"got {self.history_len}"
            )

        if self.residual_channels != 39:
            raise ValueError(
                "V30 requires residual_channels=39, "
                f"got {self.residual_channels}"
            )

        self.time_embedding = RFV1SinusoidalTimeEmbedding(
            self.time_dim
        )

        self.time_mlp = RFV1TimeMLP(
            self.time_dim
        )

        self.history_projection = nn.Sequential(
            nn.Conv2d(
                self.history_len * self.condition_channels,
                self.hidden_context_channels,
                kernel_size=1,
            ),
            nn.SiLU(),
        )

        self.residual_encoder = RFV1ResidualEncoder3D(
            condition_channels=self.condition_channels,
            hidden_context_channels=self.hidden_context_channels,
            residual_channels=self.residual_channels,
            base_channels=self.base_channels,
            future_len=self.future_len,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

        self.bottleneck_in = RFV1TimeResBlock3D(
            self.base_channels * 4,
            self.base_channels * 4,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

        self.bottleneck = RFV1TimeResBlock3D(
            self.base_channels * 4,
            self.base_channels * 4,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

        if self.use_mid_attention:
            self.attn_mid = RFV1SpatialSelfAttention3D(
                channels=self.base_channels * 4,
                num_heads=8,
                groups=groups,
            )
        else:
            self.attn_mid = nn.Identity()

        if self.use_temporal_mid_attention:
            self.temporal_attn_mid = RFV1TemporalSelfAttention3D(
                channels=self.base_channels * 4,
                num_heads=8,
                groups=groups,
            )
        else:
            self.temporal_attn_mid = nn.Identity()

        self.up2 = RFV1VAEStyleUpBlock3D(
            in_ch=self.base_channels * 4,
            res_skip_ch=self.base_channels * 4,
            out_ch=self.base_channels * 4,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

        self.up1 = RFV1VAEStyleUpBlock3D(
            in_ch=self.base_channels * 4,
            res_skip_ch=self.base_channels * 2,
            out_ch=self.base_channels * 2,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

        self.up0 = RFV1VAEStyleUpBlock3D(
            in_ch=self.base_channels * 2,
            res_skip_ch=self.base_channels,
            out_ch=self.base_channels,
            time_dim=self.time_dim,
            groups=groups,
            dropout=dropout,
        )

        self.out_norm = nn.GroupNorm(
            _rfv1_group_count(
                self.base_channels,
                groups,
            ),
            self.base_channels,
        )

        self.out_conv = nn.Conv3d(
            self.base_channels,
            self.residual_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        nn.init.normal_(
            self.out_conv.weight,
            mean=0.0,
            std=float(out_init_std),
        )

        if self.out_conv.bias is not None:
            nn.init.zeros_(
                self.out_conv.bias
            )

    def forward(
        self,
        residual_t,
        t,
        y_base,
        x_hist,
    ):
        _rfv1_check_btchw(
            residual_t,
            "residual_t",
            self.residual_channels,
        )

        _rfv1_check_btchw(
            y_base,
            "y_base",
            self.condition_channels,
        )

        _rfv1_check_btchw(
            x_hist,
            "x_hist",
            self.condition_channels,
        )

        if (
            t.ndim != 1
            or t.size(0) != residual_t.size(0)
        ):
            raise ValueError(
                f"Invalid timestep shape: {tuple(t.shape)}"
            )

        if (
            residual_t.size(0) != y_base.size(0)
            or residual_t.size(1) != y_base.size(1)
            or residual_t.shape[-2:] != y_base.shape[-2:]
        ):
            raise ValueError(
                "residual_t/y_base shape mismatch: "
                f"{tuple(residual_t.shape)} vs "
                f"{tuple(y_base.shape)}"
            )

        if (
            x_hist.size(0) != residual_t.size(0)
            or x_hist.size(1) != self.history_len
            or x_hist.shape[-2:] != residual_t.shape[-2:]
        ):
            raise ValueError(
                "x_hist must be [B,12,157,H,W], "
                f"got {tuple(x_hist.shape)}"
            )

        _, tt, _, h, w = residual_t.shape

        if int(tt) != self.future_len:
            raise ValueError(
                "RFV_Vonly_23 requires "
                f"future_len={self.future_len}, "
                f"got T={int(tt)}"
            )

        residual_3d = _rfv1_btchw_to_bcthw(
            residual_t
        )

        y_base_3d = _rfv1_btchw_to_bcthw(
            y_base
        )

        # 将12帧历史的时间维和变量通道合并。
        history_flat = x_hist.contiguous().reshape(
            x_hist.size(0),
            self.history_len * self.condition_channels,
            h,
            w,
        )

        # 单层轻量历史编码，不进行时空注意力。
        history_feature = self.history_projection(
            history_flat
        )

        # 广播到未来12个Lead。
        history_feature_3d = history_feature.unsqueeze(2).expand(
            -1,
            -1,
            tt,
            -1,
            -1,
        )

        t_emb = self.time_embedding(
            t
        )

        t_emb = self.time_mlp(
            t_emb
        )

        res_feats = self.residual_encoder(
            residual_t_3d=residual_3d,
            y_base_3d=y_base_3d,
            history_feature_3d=history_feature_3d,
            t_emb=t_emb,
        )

        x = res_feats["f3"]

        x = self.bottleneck_in(
            x,
            t_emb,
        )

        x = self.bottleneck(
            x,
            t_emb,
        )

        x = self.attn_mid(
            x
        )

        x = self.temporal_attn_mid(
            x
        )

        x = self.up2(
            x,
            res_feats["f2"],
            t_emb,
        )

        x = self.up1(
            x,
            res_feats["f1"],
            t_emb,
        )

        x = self.up0(
            x,
            res_feats["f0"],
            t_emb,
        )

        if x.shape[2:] != (
            tt,
            h,
            w,
        ):
            x = F.interpolate(
                x,
                size=(tt, h, w),
                mode="trilinear",
                align_corners=False,
            )

        x = self.out_conv(
            F.silu(
                self.out_norm(x)
            )
        )

        out = _rfv1_bcthw_to_btchw(
            x
        )

        if out.shape != residual_t.shape:
            raise RuntimeError(
                "denoiser output shape mismatch: "
                f"out={tuple(out.shape)}, "
                f"expected={tuple(residual_t.shape)}"
            )

        return out.float()


class RFV27ConditionEncoder(nn.Module):
    """
    独立的历史/未来V场条件编码器。

    输入: [B,12,39,H,W]
    输出: 三个空间尺度的时空条件特征。
    """
    def __init__(
        self,
        condition_channels=48,
        out_channels=(64, 96, 128),
        history_to_future=False,
    ):
        super().__init__()

        c = int(condition_channels)
        self.history_to_future = bool(history_to_future)

        self.stem = nn.Sequential(
            nn.Conv2d(39, c, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

        self.temporal = nn.Conv3d(
            c,
            c,
            (3, 1, 1),
            padding=(1, 0, 0),
            groups=c,
        )

        # 历史12帧与未来12 Lead处于不同时间轴。
        # 历史分支将全部历史时刻映射到每个未来Lead；
        # 未来UKT分支保持原有逐Lead时间对应。
        self.history_lead_projection = (
            nn.Linear(12, 12, bias=False)
            if self.history_to_future
            else None
        )

        if self.history_lead_projection is not None:
            nn.init.constant_(
                self.history_lead_projection.weight,
                1.0 / 12.0,
            )

        self.proj0 = nn.Conv3d(
            c, out_channels[0], 1
        )

        self.down1 = nn.Conv3d(
            c,
            c,
            (1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        self.proj1 = nn.Conv3d(
            c, out_channels[1], 1
        )

        self.down2 = nn.Conv3d(
            c,
            c,
            (1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        self.proj2 = nn.Conv3d(
            c, out_channels[2], 1
        )

    def forward(self, v):
        _rfv1_check_btchw(
            v,
            "corrector_condition_v",
            39,
        )

        if v.size(1) != 12:
            raise ValueError(
                "V27 condition requires 12 time positions"
            )

        b, lead, channel, h, w = v.shape

        z = self.stem(
            v.reshape(b * lead, channel, h, w)
        )

        z = (
            z.reshape(b, lead, -1, h, w)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )

        z = F.silu(
            z + self.temporal(z)
        )

        if self.history_lead_projection is not None:
            z = self.history_lead_projection(
                z.permute(0, 1, 3, 4, 2)
            )
            z = z.permute(
                0, 1, 4, 2, 3
            ).contiguous()

        c0 = self.proj0(z)

        z = F.silu(self.down1(z))
        c1 = self.proj1(z)

        z = F.silu(self.down2(z))
        c2 = self.proj2(z)

        return (c0, c1, c2)


class RFV27ConditionalResBlock(nn.Module):
    """
    条件空间ResNet残差块。

    对每个Lead使用共享Conv2d；
    历史/未来条件产生空间位置相关的调制参数。
    """
    def __init__(
        self,
        channels,
        time_dim=256,
        groups=8,
    ):
        super().__init__()

        c = int(channels)

        self.norm1 = nn.GroupNorm(
            _rfv1_group_count(c, groups),
            c,
        )

        self.norm2 = nn.GroupNorm(
            _rfv1_group_count(c, groups),
            c,
        )

        self.conv1 = nn.Conv2d(
            c, c, 3, padding=1
        )

        self.conv2 = nn.Conv2d(
            c, c, 3, padding=1
        )

        self.spatial_affine = nn.Conv2d(
            c * 2,
            c * 2,
            1,
        )

        self.time_flow_proj = nn.Linear(
            time_dim,
            c,
        )

    def forward(
        self,
        x,
        cond,
        time_flow_emb,
    ):
        b, c, lead, h, w = x.shape

        if cond.shape != (
            b, c * 2, lead, h, w
        ):
            raise ValueError(
                "Corrector conditional block shapes mismatch: "
                f"x={tuple(x.shape)} "
                f"cond={tuple(cond.shape)}"
            )

        x2 = (
            x.permute(0, 2, 1, 3, 4)
            .reshape(b * lead, c, h, w)
        )

        cond2 = (
            cond.permute(0, 2, 1, 3, 4)
            .reshape(b * lead, c * 2, h, w)
        )

        gamma, beta = (
            self.spatial_affine(cond2)
            .chunk(2, dim=1)
        )

        h2 = self.norm1(x2)

        h2 = (
            h2
            * (1.0 + 0.1 * torch.tanh(gamma))
            + beta
        )

        h2 = self.conv1(F.silu(h2))

        time_add = (
            self.time_flow_proj(time_flow_emb)
            .repeat_interleave(lead, dim=0)
        )

        h2 = (
            h2
            + time_add[:, :, None, None]
        )

        h2 = self.conv2(
            F.silu(self.norm2(h2))
        )

        out = x2 + h2

        return (
            out.reshape(b, lead, c, h, w)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )


class RFV27TemporalResBlock(nn.Module):
    """
    非因果时序残差块。

    kernel=(3,1,1)，仅在Lead维进行卷积；
    空间分辨率保持不变。
    """
    def __init__(
        self,
        channels,
        dilation,
    ):
        super().__init__()

        self.norm = nn.GroupNorm(
            _rfv1_group_count(channels, 8),
            channels,
        )

        self.conv = nn.Conv3d(
            channels,
            channels,
            (3, 1, 1),
            padding=(dilation, 0, 0),
            dilation=(dilation, 1, 1),
        )

        self.out = nn.Conv3d(
            channels,
            channels,
            1,
        )

    def forward(self, x):
        h = F.silu(self.norm(x))
        h = F.silu(self.conv(h))
        return x + self.out(h)


class RFV27ConditionalSpatiotemporalResNetCorrector(nn.Module):
    """
    V27 Conditional Spatiotemporal ResNet Corrector。

    完整V条件:
        历史真实V: [B,12,39,H,W]
        未来UKT V: [B,12,39,H,W]

    修正对象:
        x0_pred: [B,12,39,H,W]

    主干:
        三尺度ResNet + 非因果TCN
        + 空间条件调制 + 残差输出门控。
    """
    def __init__(
        self,
        future_len=12,
        condition_channels=48,
        spatial_channels=(64, 96, 128),
        tcn_layers=3,
        time_dim=256,
        use_ukt_condition=True,
    ):
        super().__init__()

        if (
            int(future_len) != 12
            or len(spatial_channels) != 3
            or int(tcn_layers) < 1
        ):
            raise ValueError(
                "V27 requires 12 leads, three spatial scales, "
                "and at least one TCN block"
            )

        c0, c1, c2 = [
            int(v) for v in spatial_channels
        ]

        self.use_ukt_condition = bool(
            use_ukt_condition
        )

        self.history_encoder = RFV27ConditionEncoder(
            condition_channels,
            spatial_channels,
            history_to_future=True,
        )

        self.future_encoder = RFV27ConditionEncoder(
            condition_channels,
            spatial_channels,
        )

        self.time_embedding = (
            RFV1SinusoidalTimeEmbedding(time_dim)
        )

        self.time_mlp = RFV1TimeMLP(
            time_dim
        )

        self.flow_proj = nn.Sequential(
            nn.Linear(24, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.input_proj = nn.Conv3d(
            39, c0, 1
        )

        self.enc0 = RFV27ConditionalResBlock(
            c0, time_dim
        )

        self.down1 = nn.Conv3d(
            c0,
            c1,
            (1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        self.enc1 = RFV27ConditionalResBlock(
            c1, time_dim
        )

        self.down2 = nn.Conv3d(
            c1,
            c2,
            (1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        self.core0 = RFV27ConditionalResBlock(
            c2, time_dim
        )

        self.core1 = RFV27ConditionalResBlock(
            c2, time_dim
        )

        self.temporal = nn.Sequential(
            *[
                RFV27TemporalResBlock(
                    c2, 2 ** i
                )
                for i in range(int(tcn_layers))
            ]
        )

        self.up1 = nn.Conv3d(
            c2 + c1,
            c1,
            1,
        )

        self.dec1 = RFV27ConditionalResBlock(
            c1, time_dim
        )

        self.up0 = nn.Conv3d(
            c1 + c0,
            c0,
            1,
        )

        self.dec0 = RFV27ConditionalResBlock(
            c0, time_dim
        )

        self.output_norm = nn.GroupNorm(
            _rfv1_group_count(c0, 8),
            c0,
        )

        self.output_conv = nn.Conv3d(
            c0, 39, 1
        )

        nn.init.zeros_(
            self.output_conv.weight
        )

        nn.init.zeros_(
            self.output_conv.bias
        )

        self.gate_condition_proj = nn.Linear(
            c2 * 2,
            time_dim,
        )

        self.gate_proj = nn.Linear(
            time_dim,
            future_len,
        )

        self.last_gate = None

    def encode_conditions(
        self,
        y_base,
        x_hist,
    ):
        _rfv1_check_btchw(
            y_base, "y_base", 157
        )

        _rfv1_check_btchw(
            x_hist, "x_hist", 157
        )

        if (
            y_base.shape[:2] != x_hist.shape[:2]
            or y_base.shape[-2:] != x_hist.shape[-2:]
        ):
            raise ValueError(
                "V27 condition batch/time/spatial mismatch"
            )

        hist = self.history_encoder(
            x_hist[:, :, 39:78]
        )

        future = self.future_encoder(
            y_base[:, :, 39:78]
        )

        return tuple(
            torch.cat((h, f), dim=1)
            for h, f in zip(hist, future)
        )

    def forward(
        self,
        x0_pred,
        t,
        flow_context=None,
        condition_cache=None,
        y_base=None,
        x_hist=None,
    ):
        _rfv1_check_btchw(
            x0_pred,
            "corrector_x0",
            39,
        )

        if (
            x0_pred.size(1) != 12
            or t.shape != (x0_pred.size(0),)
        ):
            raise ValueError(
                "V27 corrector requires x0_pred "
                "[B,12,39,H,W] and timestep [B]"
            )

        if condition_cache is None:
            if y_base is None or x_hist is None:
                raise ValueError(
                    "V27 corrector needs y_base/x_hist "
                    "or precomputed condition_cache"
                )

            condition_cache = (
                self.encode_conditions(y_base, x_hist)
            )

        if len(condition_cache) != 3:
            raise ValueError(
                "condition_cache must contain three spatial scales"
            )

        if self.use_ukt_condition:
            if (
                flow_context is None
                or flow_context.shape
                != (x0_pred.size(0), 24)
            ):
                raise ValueError(
                    "V27 corrector requires [B,24] "
                    "UKT Flow context"
                )

            flow_in = torch.asinh(
                flow_context.float() / 1.0e6
            )
        else:
            flow_in = torch.zeros(
                (x0_pred.size(0), 24),
                dtype=torch.float32,
                device=x0_pred.device,
            )

        time_emb = self.time_mlp(
            self.time_embedding(t)
        )

        time_flow_emb = (
            time_emb
            + self.flow_proj(flow_in)
        )

        x = self.input_proj(
            _rfv1_btchw_to_bcthw(x0_pred)
        )

        s0 = self.enc0(
            x,
            condition_cache[0],
            time_flow_emb,
        )

        s1 = self.enc1(
            self.down1(s0),
            condition_cache[1],
            time_flow_emb,
        )

        s2 = self.core0(
            self.down2(s1),
            condition_cache[2],
            time_flow_emb,
        )

        s2 = self.core1(
            s2,
            condition_cache[2],
            time_flow_emb,
        )

        s2 = self.temporal(s2)

        z = F.interpolate(
            s2,
            size=s1.shape[-3:],
            mode="trilinear",
            align_corners=False,
        )

        z = self.dec1(
            self.up1(
                torch.cat((z, s1), dim=1)
            ),
            condition_cache[1],
            time_flow_emb,
        )

        z = F.interpolate(
            z,
            size=s0.shape[-3:],
            mode="trilinear",
            align_corners=False,
        )

        z = self.dec0(
            self.up0(
                torch.cat((z, s0), dim=1)
            ),
            condition_cache[0],
            time_flow_emb,
        )

        delta = self.output_conv(
            F.silu(self.output_norm(z))
        )

        gate_cond = (
            condition_cache[2]
            .mean(dim=(2, 3, 4))
        )

        gate_emb = (
            time_flow_emb
            + self.gate_condition_proj(gate_cond)
        )

        gate = torch.sigmoid(
            self.gate_proj(gate_emb)
        ).view(
            x0_pred.size(0),
            1,
            12,
            1,
            1,
        )

        self.last_gate = gate.detach()

        return (
            x0_pred
            + _rfv1_bcthw_to_btchw(
                delta * gate
            )
        )


class RFV1FieldResidualVAEStyleDiffusion(nn.Module):
    """
    RFV_Vonly_23 V-residual conditional diffusion model。

    显式 forecast conditions:
        y_base: [B,12,157,61,105]
            frozen old UKT 的未来12步确定性预报。

        x_hist: [B,12,157,61,105]
            完整12步真实历史场。

            历史条件使用：
                reshape(T*C)
                -> single 1x1 Conv2D
                -> SiLU
                -> one dynamic history_context
                -> broadcast over future leads

    扩散对象:
        residual_norm_v: [B,12,39,61,105]

    当前主体:
        prediction_type = "x0"
        Zero-Terminal-SNR
        standard-q uniform timestep sampling

        residual path:
            noisy V residual
            -> residual_projection

        condition path:
            concat[y_base, history_context]
            -> condition_projection

        fusion:
            residual_feature
            + condition_feature
            + learnable forecast-lead embedding

        -> standard joint 12-lead 3D U-Net

    P2 timestep weighting、UKT transport auxiliary以及
    signed physical V-residual structure auxiliary
    均由训练脚本负责。

    模型本体不包含trajectory exposure training、
    deterministic correction second stage或CFG。

    本模型提供:
        q-state构造、
        v/x0/epsilon转换、
        DDIM timestep构造、
        deterministic DDIM一步更新、
        正式DDIM/DDPM采样。

    不进行multi-step BPTT，也不对模型输出或物理场做
    clip/clamp/post-hoc rescale。

    采样:
        Gaussian noise
        -> DDIM/DDPM reverse diffusion
        -> V residual_norm sample
        -> V physical residual
        -> y_base V + residual
    """
    def __init__(
        self,
        condition_channels=157,
        history_len=12,
        residual_channels=39,
        base_channels=64,
        time_dim=256,
        diffusion_steps=1000,
        prediction_type="v",
        beta_start=1e-4,
        beta_end=2e-2,
        beta_schedule="linear",
        rescale_betas_zero_snr=True,
        groups=8,
        dropout=0.0,
        use_mid_attention=True,
        use_temporal_mid_attention=True,
        out_init_std=1e-4,
        corrector_condition_channels=48,
        corrector_spatial_channels=(64, 96, 128),
        corrector_tcn_layers=3,
        corrector_use_ukt_condition=True,
    ):
        super().__init__()

        self.condition_channels = int(
            condition_channels
        )
        self.history_len = int(
            history_len
        )
        self.residual_channels = int(
            residual_channels
        )
        self.base_channels = int(base_channels)
        self.time_dim = int(time_dim)

        if self.condition_channels != 157:
            raise ValueError(
                "RFV_Vonly_23 requires "
                "condition_channels=157, "
                f"got {self.condition_channels}"
            )

        if self.history_len != 12:
            raise ValueError(
                "Full-history diffusion requires history_len=12, "
                f"got {self.history_len}"
            )

        if self.residual_channels != 39:
            raise ValueError(
                "RFV_Vonly_23 requires "
                "residual_channels=39, "
                f"got {self.residual_channels}"
            )

        self.diffusion_steps = int(
            diffusion_steps
        )
        self.timesteps = self.diffusion_steps
        self.prediction_type = (
            self._normalize_prediction_type(
                prediction_type
            )
        )
        self.beta_schedule = str(
            beta_schedule
        )
        self.rescale_betas_zero_snr = bool(
            rescale_betas_zero_snr
        )

        self.denoiser = (
            RFV1FieldResidualVAEStyleDenoiser(
                condition_channels=(
                    self.condition_channels
                ),
                history_len=(
                    self.history_len
                ),
                residual_channels=(
                    self.residual_channels
                ),
                base_channels=(
                    self.base_channels
                ),
                time_dim=self.time_dim,
                groups=groups,
                dropout=dropout,
                use_mid_attention=(
                    use_mid_attention
                ),
                use_temporal_mid_attention=(
                    use_temporal_mid_attention
                ),
                out_init_std=(
                    out_init_std
                ),
            )
        )

        self.corrector = RFV27ConditionalSpatiotemporalResNetCorrector(
            future_len=12,
            condition_channels=corrector_condition_channels,
            spatial_channels=corrector_spatial_channels,
            tcn_layers=corrector_tcn_layers,
            time_dim=self.time_dim,
            use_ukt_condition=corrector_use_ukt_condition,
        )

        # 物理V归一化参数作为Buffer保存到Checkpoint
        self.register_buffer(
            "ukt_v_scale",
            torch.tensor(1.0),
        )

        self.register_buffer(
            "ukt_v_min",
            torch.tensor(0.0),
        )

        # UKT断面垂向厚度与模型共同保存、共同迁移设备。
        self.register_buffer(
            "ukt_h_diff",
            torch.as_tensor(
                h_diff[:28],
                dtype=torch.float32,
            ).clone(),
        )

        # V30只研究H_base条件和时间注意力。
        self.corrector_enabled = False

        betas = self._make_beta_schedule(
            schedule=self.beta_schedule,
            timesteps=self.timesteps,
            beta_start=float(beta_start),
            beta_end=float(beta_end),
        )

        if self.rescale_betas_zero_snr:
            betas = self._rescale_zero_terminal_snr(
                betas
            )

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev.float())

        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod).float())
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1.0 - alphas_cumprod).float(),
        )


        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        posterior_variance = torch.clamp(posterior_variance, min=1e-20)
        self.register_buffer("posterior_variance", posterior_variance.float())

    @torch.no_grad()
    def set_ukt_flow_scaling(
        self,
        max_min_list,
    ):
        """
        从现有SODA归一化配置中提取V场反归一化参数。
        在DDP包装前调用，参数随Checkpoint保存。
        """

        factors = torch.as_tensor(
            max_min_list,
            dtype=torch.float32,
        )

        self.ukt_v_scale.copy_(
            (
                factors[2] - factors[3]
            ).to(self.ukt_v_scale.device)
        )

        self.ukt_v_min.copy_(
            factors[3].to(
                self.ukt_v_min.device
            )
        )

    def _ukt_flow_from_normalized_field(
        self,
        field,
    ):
        """
        将完整157通道归一化场计算为物理UKT Flow。

        输入：
            [B,12,157,61,105]

        输出：
            [B,12]

        使用与现有UKT一致的断面积分方法。
        """

        v = field[
            :,
            :,
            39:78,
        ].float()

        v = (
            v * self.ukt_v_scale.float()
            + self.ukt_v_min.float()
        )

        vt = 0.5 * (
            v[:, :, :, 37, 21:26]
            + v[:, :, :, 38, 21:26]
        )

        cells = 0.5 * (
            vt[..., :-1]
            + vt[..., 1:]
        )

        layers = 0.5 * (
            cells[:, :, :28]
            + cells[:, :, 1:29]
        )

        thickness = self.ukt_h_diff.to(
            dtype=v.dtype,
        ).reshape(
            1, 1, 28, 1
        )

        return (
            layers
            * thickness
            * 13000.0
            * 4.0
        ).sum(
            dim=(2, 3)
        )



    def _check_condition_inputs(self, y_base, x_hist):
        _rfv1_check_btchw(
            y_base,
            "y_base",
            self.condition_channels,
        )

        _rfv1_check_btchw(
            x_hist,
            "x_hist",
            self.condition_channels,
        )

        if tuple(y_base.shape[1:]) != (12, 157, 61, 105):
            raise ValueError(
                f"Invalid y_base shape: {tuple(y_base.shape)}"
            )

        if tuple(x_hist.shape[1:]) != (
            self.history_len, 157, 61, 105
        ):
            raise ValueError(
                f"Invalid x_hist shape: {tuple(x_hist.shape)}"
            )

        if x_hist.size(0) != y_base.size(0):
            raise ValueError(
                "x_hist/y_base batch size mismatch"
            )

    @staticmethod
    def _normalize_prediction_type(prediction_type):
        p = str(prediction_type).lower().strip()
        if p in ["epsilon", "eps", "noise"]:
            return "epsilon"
        if p in ["v", "v_prediction", "velocity"]:
            return "v"
        if p in ["x0", "sample", "x_start"]:
            return "x0"
        raise ValueError(
            f"Unsupported prediction_type={prediction_type}. "
            "Expected epsilon / v / x0."
        )

    @staticmethod
    def _make_beta_schedule(schedule, timesteps, beta_start, beta_end):
        schedule = str(schedule).lower().strip()
        timesteps = int(timesteps)

        if schedule == "linear":
            return torch.linspace(beta_start, beta_end, timesteps).float()

        if schedule == "cosine":
            steps = timesteps + 1
            s = 0.008
            x = torch.linspace(0, timesteps, steps).float()
            alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * np.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clamp(betas, min=1e-8, max=0.999).float()

        raise ValueError(f"Unsupported beta_schedule={schedule}. Expected linear / cosine.")

    @staticmethod
    def _rescale_zero_terminal_snr(
        betas,
    ):
        """
        将已有beta schedule重标定为zero-terminal-SNR。

        保持首端sqrt(alpha_bar)不变，并把末端
        sqrt(alpha_bar_T)平移到0，再还原得到新的betas。

        该操作只改变noise schedule，不修改denoiser、
        prediction type或采样器定义。
        """
        if (
            not torch.is_tensor(betas)
            or betas.ndim != 1
            or betas.numel() < 2
        ):
            raise ValueError(
                "betas must be a 1D tensor with at least two elements."
            )

        betas = betas.float()

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(
            alphas,
            dim=0,
        )
        alphas_bar_sqrt = torch.sqrt(
            alphas_cumprod
        )

        alpha0 = alphas_bar_sqrt[
            0
        ].clone()
        alphaT = alphas_bar_sqrt[
            -1
        ].clone()

        denominator = (
            alpha0 - alphaT
        )

        if float(
            denominator.abs().item()
        ) <= 0.0:
            raise RuntimeError(
                "cannot rescale beta schedule to zero terminal SNR: "
                "invalid alpha_bar endpoints."
            )

        alphas_bar_sqrt = (
            alphas_bar_sqrt - alphaT
        )

        alphas_bar_sqrt = (
            alphas_bar_sqrt
            * alpha0
            / denominator
        )

        alphas_cumprod = (
            alphas_bar_sqrt ** 2
        )

        alphas = torch.cat(
            [
                alphas_cumprod[:1],
                (
                    alphas_cumprod[1:]
                    / alphas_cumprod[:-1]
                ),
            ],
            dim=0,
        )

        betas = 1.0 - alphas

        if not torch.isfinite(
            betas
        ).all():
            raise RuntimeError(
                "zero-terminal-SNR beta rescaling produced NaN/Inf."
            )

        return betas.float()

    def extract(self, a, t, x_shape):
        if t.dtype != torch.long:
            t = t.long()
        b = t.size(0)
        out = a.gather(0, t)
        return out.view(b, *((1,) * (len(x_shape) - 1)))

    def _prepare_sampling_mask(self, sample_mask, ref_tensor):
        """
        把采样mask转换成可广播到V-only扩散状态
        [B,T,39,H,W]的格式。

        支持输入:
            [157,H,W]       完整输出场mask
            [39,H,W]        V通道mask
            [1,1,157,H,W]   完整输出场mask
            [1,1,39,H,W]    V通道mask
            [B,T,39,H,W]    已经展开的V通道mask
        """
        if sample_mask is None:
            return None

        if ref_tensor.ndim != 5:
            raise ValueError(
                "ref_tensor should be [B,T,C,H,W], "
                f"got {tuple(ref_tensor.shape)}"
            )

        if int(ref_tensor.size(2)) != self.residual_channels:
            raise ValueError(
                "sampling ref_tensor channel mismatch: "
                f"expected={self.residual_channels}, "
                f"got={tuple(ref_tensor.shape)}"
            )

        if not torch.is_tensor(sample_mask):
            sample_mask = torch.as_tensor(sample_mask)

        mask = sample_mask.to(
            device=ref_tensor.device,
            dtype=ref_tensor.dtype,
        )

        if mask.ndim == 3:
            if int(mask.size(0)) == self.condition_channels:
                mask = mask[39:78]
            elif int(mask.size(0)) != self.residual_channels:
                raise ValueError(
                    "3D sample_mask channel must be 157 or 39, "
                    f"got {tuple(mask.shape)}"
                )

            mask = mask.unsqueeze(0).unsqueeze(0)

        elif mask.ndim == 5:
            if int(mask.size(2)) == self.condition_channels:
                mask = mask[:, :, 39:78]
            elif int(mask.size(2)) != self.residual_channels:
                raise ValueError(
                    "5D sample_mask channel must be 157 or 39, "
                    f"got {tuple(mask.shape)}"
                )

        else:
            raise ValueError(
                "sample_mask should be [C,H,W] or [B,T,C,H,W], "
                f"got {tuple(mask.shape)}"
            )

        if tuple(mask.shape[-3:]) != tuple(ref_tensor.shape[-3:]):
            raise ValueError(
                "sample_mask spatial/channel mismatch: "
                f"mask={tuple(mask.shape)}, "
                f"ref={tuple(ref_tensor.shape)}"
            )

        if mask.size(0) not in [1, ref_tensor.size(0)]:
            raise ValueError(
                "sample_mask batch mismatch: "
                f"mask={tuple(mask.shape)}, "
                f"ref={tuple(ref_tensor.shape)}"
            )

        if mask.size(1) not in [1, ref_tensor.size(1)]:
            raise ValueError(
                "sample_mask time mismatch: "
                f"mask={tuple(mask.shape)}, "
                f"ref={tuple(ref_tensor.shape)}"
            )

        return mask

    def _apply_sampling_mask(self, x, sample_mask):
        mask = self._prepare_sampling_mask(sample_mask, x)
        if mask is None:
            return x
        return x * mask

    def q_sample(self, x0, t, noise=None):
        """
        前向加噪:
            x_t = sqrt(alpha_bar_t) * x0
                + sqrt(1 - alpha_bar_t) * noise
        """
        _rfv1_check_btchw(
            x0,
            "x0",
            self.residual_channels,
        )

        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alpha = self.extract(self.sqrt_alphas_cumprod, t, x0.shape).to(dtype=x0.dtype)
        sqrt_sigma = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape).to(dtype=x0.dtype)

        return sqrt_alpha * x0 + sqrt_sigma * noise

    def get_velocity(self, x0, noise, t):
        """
        v-prediction target:
            v = sqrt(alpha_bar_t) * noise
                - sqrt(1 - alpha_bar_t) * x0
        """
        sqrt_alpha = self.extract(self.sqrt_alphas_cumprod, t, x0.shape).to(dtype=x0.dtype)
        sqrt_sigma = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape).to(dtype=x0.dtype)
        return sqrt_alpha * noise - sqrt_sigma * x0

    def get_training_target(
        self,
        x0,
        noise,
        t,
        prediction_type=None,
    ):
        p = (
            self.prediction_type
            if prediction_type is None
            else self._normalize_prediction_type(
                prediction_type
            )
        )

        if p == "epsilon":
            return noise

        if p == "v":
            return self.get_velocity(
                x0=x0,
                noise=noise,
                t=t,
            )

        if p == "x0":
            return x0

        raise RuntimeError(
            f"unreachable prediction_type={p}"
        )

    

    def predict_x0_eps_from_model_output(self, model_output, x_t, t, prediction_type=None):
        """
        将模型输出统一转换为 x0_pred 和 eps_pred。

        支持:
            epsilon-prediction
            v-prediction
            x0-prediction
        """
        p = self.prediction_type if prediction_type is None else self._normalize_prediction_type(prediction_type)

        sqrt_alpha = self.extract(self.sqrt_alphas_cumprod, t, x_t.shape).to(dtype=x_t.dtype)
        sqrt_sigma = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape).to(dtype=x_t.dtype)

        if p == "epsilon":
            eps_pred = model_output
            x0_pred = (x_t - sqrt_sigma * eps_pred) / sqrt_alpha.clamp_min(1e-8)
            return x0_pred, eps_pred

        if p == "x0":
            x0_pred = model_output
            eps_pred = (x_t - sqrt_alpha * x0_pred) / sqrt_sigma.clamp_min(1e-8)
            return x0_pred, eps_pred

        if p == "v":
            v_pred = model_output
            x0_pred = sqrt_alpha * x_t - sqrt_sigma * v_pred
            eps_pred = sqrt_sigma * x_t + sqrt_alpha * v_pred
            return x0_pred, eps_pred

        raise RuntimeError(f"unreachable prediction_type={p}")

    def build_ddim_timesteps(
        self,
        sample_steps,
        target_device=None,
    ):
        """
        构造与正式DDIM采样完全一致的trailing timestep序列。

        例如：
            diffusion_steps=1000, sample_steps=50

        返回：
            999, 979, 959, ..., 39, 19

        该函数仅服务于正式DDIM采样，
        保持所有采样调用使用同一套trailing timestep定义。
        """
        sample_steps = int(
            sample_steps
        )

        if sample_steps <= 0:
            raise ValueError(
                f"sample_steps must be > 0, got {sample_steps}"
            )

        if sample_steps > self.timesteps:
            raise ValueError(
                "sample_steps cannot exceed diffusion timesteps: "
                f"sample_steps={sample_steps}, "
                f"timesteps={self.timesteps}"
            )

        if target_device is None:
            target_device = self.betas.device

        if sample_steps == self.timesteps:
            time_seq = torch.arange(
                self.timesteps - 1,
                -1,
                -1,
                device=target_device,
                dtype=torch.long,
            )

        else:
            step_ratio = (
                float(self.timesteps)
                / float(sample_steps)
            )

            step_indices = torch.arange(
                sample_steps,
                device=target_device,
                dtype=torch.float64,
            )

            time_seq = torch.round(
                float(self.timesteps)
                - step_indices * step_ratio
            ).long() - 1

            time_seq = time_seq.clamp(
                min=0,
                max=self.timesteps - 1,
            )

            time_seq = torch.unique_consecutive(
                time_seq
            )

        if int(
            time_seq[0].item()
        ) != self.timesteps - 1:
            raise RuntimeError(
                "trailing DDIM sequence must start "
                "from the highest diffusion timestep: "
                f"expected={self.timesteps - 1}, "
                f"got={int(time_seq[0].item())}"
            )

        if bool(
            (
                time_seq[1:]
                >= time_seq[:-1]
            ).any().item()
        ):
            raise RuntimeError(
                "DDIM timestep sequence must be "
                "strictly descending: "
                f"{time_seq.tolist()}"
            )

        return time_seq


    def ddim_deterministic_step_from_model_output(
        self,
        x_t,
        t,
        t_next,
        model_output,
        y_base,
        x_hist,
        prediction_type=None,
        sample_mask=None,
    ):
        """
        标准确定性DDIM一步更新。

        固定eta=0:
            x_t
            -> model_output
            -> x0_pred, eps_pred
            -> x_{t_next}

        不做任何clip / clamp / post-hoc rescale。
        sample_mask仅复用现有海陆mask闭环。
        """
        _rfv1_check_btchw(
            x_t,
            "x_t",
            self.residual_channels,
        )

        if (
            t.ndim != 1
            or t_next.ndim != 1
            or t.size(0) != x_t.size(0)
            or t_next.size(0) != x_t.size(0)
        ):
            raise ValueError(
                "t/t_next should both be [B], "
                f"got t={tuple(t.shape)}, "
                f"t_next={tuple(t_next.shape)}, "
                f"B={x_t.size(0)}"
            )

        if model_output.shape != x_t.shape:
            raise ValueError(
                "model_output/x_t shape mismatch: "
                f"model_output={tuple(model_output.shape)}, "
                f"x_t={tuple(x_t.shape)}"
            )

        if bool((t_next >= t).any().item()):
            raise ValueError(
                "DDIM transition requires t_next < t for every sample, "
                f"got t_min/max={int(t.min().item())}/"
                f"{int(t.max().item())}, "
                f"t_next_min/max={int(t_next.min().item())}/"
                f"{int(t_next.max().item())}"
            )

        x_t_for_step = self._apply_sampling_mask(
            x_t,
            sample_mask,
        )

        model_output_for_step = self._apply_sampling_mask(
            model_output,
            sample_mask,
        )

        x0_pred, eps_pred = (
            self.predict_x0_eps_from_model_output(
                model_output=model_output_for_step,
                x_t=x_t_for_step,
                t=t,
                prediction_type=prediction_type,
            )
        )

        x0_pred = self._apply_sampling_mask(
            x0_pred,
            sample_mask,
        )

        x0_pred = self.refine_x0(
            x0_pred=x0_pred,
            t=t,
            y_base=y_base,
            x_hist=x_hist,
            sample_mask=sample_mask,
        )

        sqrt_alpha_t = self.extract(
            self.sqrt_alphas_cumprod,
            t,
            x_t.shape,
        ).to(dtype=x_t.dtype)

        sqrt_sigma_t = self.extract(
            self.sqrt_one_minus_alphas_cumprod,
            t,
            x_t.shape,
        ).to(dtype=x_t.dtype)

        eps_pred = (
            x_t_for_step
            - sqrt_alpha_t * x0_pred
        ) / sqrt_sigma_t.clamp_min(1e-8)

        eps_pred = self._apply_sampling_mask(
            eps_pred,
            sample_mask,
        )

        alpha_next = self.extract(
            self.alphas_cumprod,
            t_next,
            x_t.shape,
        ).to(dtype=x_t.dtype)

        x_next = (
            torch.sqrt(alpha_next) * x0_pred
            + torch.sqrt(
                1.0 - alpha_next
            ) * eps_pred
        )

        x_next = self._apply_sampling_mask(
            x_next,
            sample_mask,
        )

        return x_next, x0_pred, eps_pred








    def refine_x0(
        self,
        x0_pred,
        t,
        y_base,
        x_hist,
        sample_mask=None,
        stop_gradient=False,
        condition_cache=None,
        flow_context_cache=None,
    ):
        """
        V30 NoCorrector路径：
        直接使用U-Net生成的x0，不做额外订正。
        """
        if self.corrector_enabled:
            raise RuntimeError(
                "V30 only supports NoCorrector"
            )

        return self._apply_sampling_mask(
            x0_pred,
            sample_mask,
        )

    def forward(
        self,
        residual_t,
        t,
        y_base,
        x_hist,
        prediction_type=None,
        return_corrector=False,
    ):
        """
        普通forward输出由self.prediction_type决定；x0模式直接预测标准化V残差。
        return_corrector=True时：
            同时输出
            1. 原U-Net的model_output
            2. Corrector修正后的x0_corrected

        训练时对Corrector输入执行stop-gradient。
        """

        model_output = self.denoiser(
            residual_t=residual_t,
            t=t,
            y_base=y_base,
            x_hist=x_hist,
        )

        if not return_corrector:
            return model_output

        x0_pred, _ = (
            self.predict_x0_eps_from_model_output(
                model_output=model_output,
                x_t=residual_t,
                t=t,
                prediction_type=prediction_type,
            )
        )

        x0_corrected = self.refine_x0(
            x0_pred=x0_pred,
            t=t,
            y_base=y_base,
            x_hist=x_hist,
            stop_gradient=True,
        )

        return model_output, x0_corrected


    def p_losses(
        self,
        x0,
        y_base,
        x_hist,
        t=None,
        noise=None,
        prediction_type=None,
    ):
        _rfv1_check_btchw(
            x0,
            "x0",
            self.residual_channels,
        )

        self._check_condition_inputs(
            y_base=y_base,
            x_hist=x_hist,
        )

        expected_x0_shape = (
            int(y_base.size(0)),
            int(y_base.size(1)),
            self.residual_channels,
            int(y_base.size(3)),
            int(y_base.size(4)),
        )

        if tuple(x0.shape) != expected_x0_shape:
            raise ValueError(
                "V residual x0 shape mismatch: "
                f"expected={expected_x0_shape}, "
                f"got={tuple(x0.shape)}"
            )

        batch_size_now = int(
            x0.size(0)
        )

        if t is None:
            t = torch.randint(
                0,
                self.timesteps,
                (batch_size_now,),
                device=x0.device,
                dtype=torch.long,
            )
        else:
            t = t.to(
                device=x0.device,
                dtype=torch.long,
            )

        if noise is None:
            noise = torch.randn_like(
                x0
            )

        x_t = self.q_sample(
            x0=x0,
            t=t,
            noise=noise,
        )

        model_output = self.forward(
            residual_t=x_t,
            t=t,
            y_base=y_base,
            x_hist=x_hist,
            prediction_type=prediction_type,
        )

        target = self.get_training_target(
            x0=x0,
            noise=noise,
            t=t,
            prediction_type=prediction_type,
        )

        loss = F.mse_loss(
            model_output,
            target,
        )

        return (
            loss,
            model_output,
            target,
            x_t,
            t,
        )


    @torch.no_grad()
    def p_sample(
        self,
        x_t,
        t,
        y_base,
        x_hist,
        prediction_type=None,
        sample_mask=None,
    ):
        self._check_condition_inputs(
            y_base=y_base,
            x_hist=x_hist,
        )

        x_t = self._apply_sampling_mask(
            x_t,
            sample_mask,
        )

        model_output = self.forward(
            residual_t=x_t,
            t=t,
            y_base=y_base,
            x_hist=x_hist,
            prediction_type=prediction_type,
        )

        model_output = self._apply_sampling_mask(
            model_output,
            sample_mask,
        )

        x0_pred, _ = (
            self.predict_x0_eps_from_model_output(
                model_output=model_output,
                x_t=x_t,
                t=t,
                prediction_type=prediction_type,
            )
        )

        x0_pred = self._apply_sampling_mask(
            x0_pred,
            sample_mask,
        )

        x0_pred = self.refine_x0(
            x0_pred=x0_pred,
            t=t,
            y_base=y_base,
            x_hist=x_hist,
            sample_mask=sample_mask,
        )

        beta_t = self.extract(
            self.betas,
            t,
            x_t.shape,
        ).to(dtype=x_t.dtype)

        alpha_t = self.extract(
            self.alphas,
            t,
            x_t.shape,
        ).to(dtype=x_t.dtype)

        alpha_bar_t = self.extract(
            self.alphas_cumprod,
            t,
            x_t.shape,
        ).to(dtype=x_t.dtype)

        alpha_bar_prev_t = self.extract(
            self.alphas_cumprod_prev,
            t,
            x_t.shape,
        ).to(dtype=x_t.dtype)

        denominator = (
            1.0 - alpha_bar_t
        ).clamp_min(1e-12)

        posterior_mean_coef_x0 = (
            beta_t
            * torch.sqrt(alpha_bar_prev_t)
            / denominator
        )

        posterior_mean_coef_xt = (
            torch.sqrt(alpha_t)
            * (1.0 - alpha_bar_prev_t)
            / denominator
        )

        model_mean = (
            posterior_mean_coef_x0 * x0_pred
            + posterior_mean_coef_xt * x_t
        )

        model_mean = self._apply_sampling_mask(
            model_mean,
            sample_mask,
        )

        posterior_var_t = self.extract(
            self.posterior_variance,
            t,
            x_t.shape,
        ).to(dtype=x_t.dtype)

        noise = torch.randn_like(
            x_t
        )

        noise = self._apply_sampling_mask(
            noise,
            sample_mask,
        )

        nonzero_mask = (
            (t != 0)
            .float()
            .view(
                x_t.size(0),
                *((1,) * (x_t.ndim - 1)),
            )
            .to(dtype=x_t.dtype)
        )

        x_prev = (
            model_mean
            + nonzero_mask
            * torch.sqrt(posterior_var_t)
            * noise
        )

        return self._apply_sampling_mask(
            x_prev,
            sample_mask,
        )


    @torch.no_grad()
    def ddim_sample(
        self,
        y_base,
        x_hist,
        shape=None,
        sample_steps=50,
        eta=0.0,
        prediction_type=None,
        sample_mask=None,
        condition_cache=None,
        flow_context_cache=None,
        step_callback=None,
    ):
        self._check_condition_inputs(
            y_base=y_base,
            x_hist=x_hist,
        )

        expected_shape = (
            int(y_base.size(0)),
            int(y_base.size(1)),
            self.residual_channels,
            int(y_base.size(3)),
            int(y_base.size(4)),
        )

        if shape is None:
            shape = expected_shape

        if tuple(shape) != expected_shape:
            raise ValueError(
                "V-only sampling shape mismatch: "
                f"expected={expected_shape}, "
                f"got={tuple(shape)}"
            )

        device_ = y_base.device

        x = torch.randn(
            shape,
            device=device_,
            dtype=y_base.dtype,
        )

        x = self._apply_sampling_mask(
            x,
            sample_mask,
        )

        time_seq = self.build_ddim_timesteps(
            sample_steps=sample_steps,
            target_device=device_,
        )

        for i, timestep in enumerate(
            time_seq
        ):
            x = self._apply_sampling_mask(
                x,
                sample_mask,
            )

            t = torch.full(
                (shape[0],),
                int(timestep.item()),
                device=device_,
                dtype=torch.long,
            )

            model_output = self.forward(
                residual_t=x,
                t=t,
                y_base=y_base,
                x_hist=x_hist,
                prediction_type=prediction_type,
            )

            model_output = self._apply_sampling_mask(
                model_output,
                sample_mask,
            )

            x0_pred, eps_pred = (
                self.predict_x0_eps_from_model_output(
                    model_output=model_output,
                    x_t=x,
                    t=t,
                    prediction_type=prediction_type,
                )
            )

            x0_pred = self._apply_sampling_mask(
                x0_pred,
                sample_mask,
            )

            x0_before = x0_pred

            x0_pred = self.refine_x0(
                x0_pred=x0_pred,
                t=t,
                y_base=y_base,
                x_hist=x_hist,
                sample_mask=sample_mask,
                condition_cache=condition_cache,
                flow_context_cache=flow_context_cache,
            )

            if step_callback is not None:
                gate = (
                    self.corrector.last_gate
                    if self.corrector_enabled
                    else None
                )

                step_callback(
                    i,
                    t,
                    x0_before,
                    x0_pred,
                    gate,
                )

            sqrt_alpha_t = self.extract(
                self.sqrt_alphas_cumprod,
                t,
                x.shape,
            ).to(dtype=x.dtype)

            sqrt_sigma_t = self.extract(
                self.sqrt_one_minus_alphas_cumprod,
                t,
                x.shape,
            ).to(dtype=x.dtype)

            eps_pred = (
                x - sqrt_alpha_t * x0_pred
            ) / sqrt_sigma_t.clamp_min(1e-8)

            eps_pred = self._apply_sampling_mask(
                eps_pred,
                sample_mask,
            )

            if i == len(time_seq) - 1:
                x = self._apply_sampling_mask(
                    x0_pred,
                    sample_mask,
                )
                continue

            t_next_value = int(
                time_seq[
                    i + 1
                ].item()
            )

            alpha_t = self.extract(
                self.alphas_cumprod,
                t,
                x.shape,
            ).to(dtype=x.dtype)

            t_next = torch.full(
                (shape[0],),
                t_next_value,
                device=device_,
                dtype=torch.long,
            )

            alpha_next = self.extract(
                self.alphas_cumprod,
                t_next,
                x.shape,
            ).to(dtype=x.dtype)

            if eta > 0.0:
                sigma = float(eta) * torch.sqrt(
                    (
                        (1.0 - alpha_next)
                        / (1.0 - alpha_t).clamp_min(1e-8)
                    )
                    * (
                        1.0
                        - alpha_t
                        / alpha_next.clamp_min(1e-8)
                    ).clamp_min(0.0)
                )
            else:
                sigma = torch.zeros_like(
                    alpha_t
                )

            dir_xt = torch.sqrt(
                (
                    1.0
                    - alpha_next
                    - sigma ** 2
                ).clamp_min(0.0)
            ) * eps_pred

            if eta > 0.0:
                noise = torch.randn_like(
                    x
                )
            else:
                noise = torch.zeros_like(
                    x
                )

            noise = self._apply_sampling_mask(
                noise,
                sample_mask,
            )

            x = (
                torch.sqrt(alpha_next) * x0_pred
                + dir_xt
                + sigma * noise
            )

            x = self._apply_sampling_mask(
                x,
                sample_mask,
            )

        return self._apply_sampling_mask(
            x,
            sample_mask,
        ).float()


    @torch.no_grad()
    def ddpm_sample(
        self,
        y_base,
        x_hist,
        shape=None,
        sample_steps=None,
        prediction_type=None,
        sample_mask=None,
    ):
        self._check_condition_inputs(
            y_base=y_base,
            x_hist=x_hist,
        )

        expected_shape = (
            int(y_base.size(0)),
            int(y_base.size(1)),
            self.residual_channels,
            int(y_base.size(3)),
            int(y_base.size(4)),
        )

        if shape is None:
            shape = expected_shape

        if tuple(shape) != expected_shape:
            raise ValueError(
                "V-only sampling shape mismatch: "
                f"expected={expected_shape}, "
                f"got={tuple(shape)}"
            )

        if (
            sample_steps is not None
            and int(sample_steps)
            != self.timesteps
        ):
            raise NotImplementedError(
                "ddpm_sample only supports "
                "full diffusion_steps. "
                "Use sampler='ddim' for "
                "fewer sample steps."
            )

        x = torch.randn(
            shape,
            device=y_base.device,
            dtype=y_base.dtype,
        )

        x = self._apply_sampling_mask(
            x,
            sample_mask,
        )

        for i in reversed(
            range(self.timesteps)
        ):
            t = torch.full(
                (shape[0],),
                i,
                device=y_base.device,
                dtype=torch.long,
            )

            x = self.p_sample(
                x_t=x,
                t=t,
                y_base=y_base,
                x_hist=x_hist,
                prediction_type=prediction_type,
                sample_mask=sample_mask,
            )

        return self._apply_sampling_mask(
            x,
            sample_mask,
        ).float()


    @torch.no_grad()
    def sample(
        self,
        y_base,
        x_hist,
        shape=None,
        sample_steps=50,
        sampler="ddim",
        eta=0.0,
        prediction_type=None,
        sample_mask=None,
        condition_cache=None,
        flow_context_cache=None,
        step_callback=None,
    ):
        sampler = str(
            sampler
        ).lower().strip()

        if sampler == "ddim":
            return self.ddim_sample(
                y_base=y_base,
                x_hist=x_hist,
                shape=shape,
                sample_steps=sample_steps,
                eta=eta,
                prediction_type=prediction_type,
                sample_mask=sample_mask,
                condition_cache=condition_cache,
                flow_context_cache=flow_context_cache,
                step_callback=step_callback,
            )

        if sampler == "ddpm":
            return self.ddpm_sample(
                y_base=y_base,
                x_hist=x_hist,
                shape=shape,
                sample_steps=sample_steps,
                prediction_type=prediction_type,
                sample_mask=sample_mask,
            )

        raise ValueError(
            f"Unsupported sampler={sampler}. "
            "Expected ddim / ddpm."
        )


    @torch.no_grad()
    def sample_members(
        self,
        y_base,
        x_hist,
        num_members=1,
        sample_steps=50,
        sampler="ddim",
        eta=0.0,
        prediction_type=None,
        return_member_first=True,
        sample_mask=None,
        step_callback=None,
    ):
        self._check_condition_inputs(
            y_base=y_base,
            x_hist=x_hist,
        )

        sample_shape = (
            int(y_base.size(0)),
            int(y_base.size(1)),
            self.residual_channels,
            int(y_base.size(3)),
            int(y_base.size(4)),
        )

        # 同一批样本的历史与未来条件不随DDIM步骤变化。
        # 在完整集合采样期间共享静态条件特征。
        condition_cache = None
        flow_context_cache = None

        if self.corrector_enabled:
            raise RuntimeError(
                "V30 only supports NoCorrector"
            )

        samples = []

        for member_idx in range(
            int(num_members)
        ):
            member_callback = None

            if step_callback is not None:
                if str(sampler).lower() != "ddim":
                    raise ValueError(
                        "V27 step diagnostics currently require DDIM"
                    )

                def member_callback(
                    step_idx,
                    t,
                    before,
                    after,
                    gate,
                ):
                    step_callback(
                        member_idx,
                        step_idx,
                        t,
                        before,
                        after,
                        gate,
                    )

            sample = self.sample(
                y_base=y_base,
                x_hist=x_hist,
                shape=sample_shape,
                sample_steps=sample_steps,
                sampler=sampler,
                eta=eta,
                prediction_type=prediction_type,
                sample_mask=sample_mask,
                condition_cache=condition_cache,
                flow_context_cache=flow_context_cache,
                step_callback=member_callback,
            )

            samples.append(
                sample
            )

        out = torch.stack(
            samples,
            dim=0,
        )

        if return_member_first:
            return out

        return out.permute(
            1,
            0,
            2,
            3,
            4,
            5,
        ).contiguous()

# 兼容更短的类名。
RFV1FieldResidualDiffusion = RFV1FieldResidualVAEStyleDiffusion

# RFV2 只改变训练目标和评估体系，不改变扩散模型主体结构。
# 使用别名便于训练脚本/测试脚本保存 checkpoint 时区分版本。
RFV2FieldResidualFlowAwareDiffusion = RFV1FieldResidualVAEStyleDiffusion
RFV2FieldResidualDiffusion = RFV1FieldResidualVAEStyleDiffusion

rnn1 = RNN(
    channel_var[0],
    len(hidden_var[0]),
    hidden_var[0],
    st_cell_params_3d_u,
    mim_n_params_3d_u,
    input_len,
)
rnn2 = RNN(
    channel_var[0],
    len(hidden_var[0]),
    hidden_var[0],
    st_cell_params_3d_v,
    mim_n_params_3d_v,
    input_len,
)
rnn3 = RNN(
    channel_var[0],
    len(hidden_var[0]),
    hidden_var[0],
    st_cell_params_3d_temp,
    mim_n_params_3d_temp,
    input_len,
)
rnn4 = RNN(
    channel_var[0],
    len(hidden_var[0]),
    hidden_var[0],
    st_cell_params_3d_salt,
    mim_n_params_3d_salt,
    input_len,
)
rnn5 = RNN(
    channel_var[1],
    len(hidden_var[1]),
    hidden_var[1],
    st_cell_params_2d,
    mim_n_params_2d,
    input_len,
)
"""rnn6 = RNN(channel_var[1], len(hidden_var[1]), hidden_var[1], st_cell_params_2dx, mim_n_params_2dx, input_len)
rnn7 = RNN(channel_var[1], len(hidden_var[1]), hidden_var[1], st_cell_params_2dy, mim_n_params_2dy, input_len)"""


def build_old_ukt_forecast_model(map_tensor):
    """
    构造用于在线生成y_base的完整旧UKT模型。

    权重由训练脚本加载；该函数只负责按照旧UKT原结构组装模型。
    """
    return JointModel(
        rnn1,
        rnn2,
        rnn3,
        rnn4,
        rnn5,
        map_tensor,
        pre_params,
        after_params,
    )




