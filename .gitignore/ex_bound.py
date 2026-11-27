import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Qt5Agg")      # 指定后端
from scipy.interpolate import interp1d

# 所有探测器
# class ExBound():
#     def __init__(self):
#         # self.data=np.array(
#         #   [[8.219306294384465e-7, 0.000008543870876822165],
#         #   [8.376776400682907e-7, 1.1998768951947176e-9],
#         #   [9.037409390018166e-7, 2.2331652606928804e-10],
#         #   [0.0000010926008611173735, 7.42170344873046e-11],
#         #   [0.0000016905264807109745, 1.3034906300958645e-11],
#         #   [0.000020698270862772337, 1.5640282901548193e-14],
#         #   [0.00009812015865332511, 6.446923516871386e-16],
#         #   [0.0001835423397751769, 2.270466549687652e-16],
#         #   [0.0003847377804047617, 1.0685060324987146e-16],
#         #   [0.0007913190999446886, 2.3664684534895995e-17],
#         #   [0.0030445035410461637, 1.0336856545868839e-18],
#         #   [0.0576751869578414, 4.020837732240761e-20],
#         #   [0.09812015865332531, 2.6795233994568864e-20],
#         #   [0.18009203498342863, 3.188578565335188e-20],
#         #   [0.27340923945690365, 6.393746240363853e-20],
#         #   [0.5212342761838417, 2.5708216133627487e-19],
#         #   [1.5969697997905237, 9.917515266982319e-18],
#         #   [2.821950883690132, 1.0083170764851249e-16],
#         #   [5.915316982076696, 3.67069416489375e-15],
#         #   [8.645959300182076, 3.136193697315677e-14],
#         #   [11.277109623929647, 1.6850729422043859e-13],
#         #   [12.399569106847274, 9.436699895153339e-14],
#         #   [15.86899599556379, 4.441012692408294e-14],
#         #   [21.498966472203787, 3.323400905147432e-14],
#         #   [37.99009063453643, 6.664092355608748e-14],
#         #   [92.6900181144282, 6.775404867593294e-13],
#         #   [56.590984946637356, 1.7856591402995183e-13]])
#
#         self.data=np.array(
#             [[0.00000962602383754179, 0.000009577082839215478],
#             [0.000009626023837541828, 1.475369510707445e-9],
#             [0.00003796272260227101, 3.231345367111612e-10],
#             [0.00006954389434547677, 4.0604960137395425e-11],
#             [0.0008264844065651943, 5.1657897857923694e-14],
#             [0.0017792764371624512, 1.831194960385724e-14],
#             [0.003130533140962953, 1.638616077929339e-14],
#             [0.008820074414559757, 6.694794727299321e-14],
#             [0.01637631425158118, 5.133998814775233e-13],
#             [0.041992747837339243, 1.1106479197496928e-11],
#             [0.1390385870388164, 9.459568222154957e-10],
#             [0.16560929666917645, 3.724307884153208e-9],
#             [0.16560929666917646, 3.724307884153208e-7],
#             [0.16560929666917647, 0.000009577082839215478]]
#         )
#
#
#
#         self.xdata=self.data[:,0]
#         self.ydata=self.data[:,1]
#
#         self.logOmegadata = interp1d(
#             np.log10(self.xdata),
#             np.log10(self.ydata),
#             kind="linear",
#             fill_value="extrapolate"
#         )
#         self.logFdata = interp1d(
#             np.log10(self.ydata),
#             np.log10(self.xdata),
#             kind="linear",
#             fill_value="extrapolate"
#             )
#         return
#     def OmegaBound(self,f):
#           if f>=8.219306294384465e-7 and f<=56.590984946637356:
#                 return 10 ** self.logOmegadata(np.log10(f))
#           else:
#                 return np.nan
#
#     def FBound(self,omega):
#           if omega>=2.6795233994568864e-20:
#                 return 10 ** self.logFdata(np.log10(omega))
#           else:
#                 return np.nan
#
#     def CurveBound(self, ax, npoints=500, **plot_kwargs):
#         """
#         在给定的 ax 上画实验限制曲线（和 reward 完全一致）
#         """
#         fmin, fmax = self.xdata.min(), self.xdata.max()
#         f = np.logspace(np.log10(fmin), np.log10(fmax), npoints)
#
#         omega = 10 ** self.logOmegadata(np.log10(f))
#
#         ax.plot(
#             np.log10(f),
#             np.log10(omega),
#             **plot_kwargs
#         )
#
#     def CurveBound_logax(self, ax, npoints=500, **plot_kwargs):
#         """
#         在给定的 ax 上画实验限制曲线（和 reward 完全一致）
#         """
#         fmin, fmax = self.xdata.min(), self.xdata.max()
#         f = np.logspace(np.log10(fmin), np.log10(fmax), npoints)
#
#         omega = 10 ** self.logOmegadata(np.log10(f))
#
#         ax.plot(
#             f,
#             omega,
#             **plot_kwargs
#         )


class ExBound():
    def __init__(self):
        # LISA TAIJI/TIANQIN
        self.data = np.array(
            [[0.00000962602383754179, 0.000009577082839215478],
             [0.000009626023837541828, 1.475369510707445e-9],
             [0.00003796272260227101, 3.231345367111612e-10],
             [0.00006954389434547677, 4.0604960137395425e-11],
             [0.0008264844065651943, 5.1657897857923694e-14],
             [0.0017792764371624512, 1.831194960385724e-14],
             [0.003130533140962953, 1.638616077929339e-14],
             [0.008820074414559757, 6.694794727299321e-14],
             [0.01637631425158118, 5.133998814775233e-13],
             [0.041992747837339243, 1.1106479197496928e-11],
             [0.1390385870388164, 9.459568222154957e-10],
             [0.16560929666917645, 3.724307884153208e-9],
             [0.16560929666917646, 3.724307884153208e-7],
             [0.16560929666917647, 0.000009577082839215478]]
        )

        self.xdata = self.data[:, 0]
        self.ydata = self.data[:, 1]

        # 正向插值
        self.logOmegadata = interp1d(
            np.log10(self.xdata),
            np.log10(self.ydata),
            kind="linear",
            fill_value="extrapolate"
        )

        # 找到曲线的振幅最低点索引
        min_idx = np.argmin(self.ydata)

        # 拆分为左支和右支
        xdata_left = self.xdata[:min_idx + 1]
        ydata_left = self.ydata[:min_idx + 1]

        xdata_right = self.xdata[min_idx:]
        ydata_right = self.ydata[min_idx:]

        # 分别插值
        self.logFdata_left = interp1d(
            np.log10(ydata_left)[::-1],
            np.log10(xdata_left)[::-1],
            kind="linear",
            bounds_error=False,
            fill_value=np.nan
        )

        # 右支的 ydata 本身就是递增的，直接用
        self.logFdata_right = interp1d(
            np.log10(ydata_right),
            np.log10(xdata_right),
            kind="linear",
            bounds_error=False,
            fill_value=np.nan
        )

    def OmegaBound(self, f):
        # 计算振幅交点
        if self.xdata.min() <= f <= self.xdata.max():
            return 10 ** self.logOmegadata(np.log10(f))
        else:
            return np.nan

    def FBound(self, omega):
        # 计算左右两侧的频率交点(f_left, f_right)
        log_omega = np.log10(omega)

        f_left = float(10 ** self.logFdata_left(log_omega))
        f_right = float(10 ** self.logFdata_right(log_omega))

        return f_left, f_right

    def CurveBound(self, ax, npoints=500, **plot_kwargs):
        # 作图
        fmin, fmax = self.xdata.min(), self.xdata.max()
        f = np.logspace(np.log10(fmin), np.log10(fmax), npoints)

        omega = 10 ** self.logOmegadata(np.log10(f))

        ax.plot(
            np.log10(f),
            np.log10(omega),
            **plot_kwargs
        )

    def CurveBound_logax(self, ax, npoints=500, **plot_kwargs):
        # 作图
        fmin, fmax = self.xdata.min(), self.xdata.max()
        f = np.logspace(np.log10(fmin), np.log10(fmax), npoints)

        omega = 10 ** self.logOmegadata(np.log10(f))

        ax.plot(
            f,
            omega,
            **plot_kwargs
        )

