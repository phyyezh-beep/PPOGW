# 迁移
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import GI_lowT_0508 as GW
import time
import os
import csv
import matplotlib

matplotlib.use("QT5Agg")
import matplotlib.pyplot as plt
import ex_bound
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
import multiprocessing as mp

Bound = ex_bound.ExBound()

GLOBAL_HISTORY = []  # 记录所有找到的有效点 (log10g, log10v, log10lam, log_fpeak, log_omegahhpeak)

def generate_candidates_adaptive(history, num_candidates=5000, decay_parameter=1 / 200, clip_max=0.9,
                                 clip_min=0.15):  ###################！！！！！！！！！！！！！
    # 生成初始点

    # 参数上下界
    low = np.array([-2, 0, -5], dtype=np.float32)
    high = np.array([0, 1, -1], dtype=np.float32)

    # 总有效点少于 200 个时，完全随机取点 （小区间100，大区间200）
    if len(history) < 100:  ########################！！！！！！！！！！！！！！！！！
        candidates = np.random.uniform(low, high, size=(num_candidates, 3)).astype(np.float32)
        sources = np.zeros(num_candidates, dtype=np.int32)  # 0 表示随机抽取
        return candidates, sources

    history_data = np.array(history)
    params = history_data[:, :3]
    f_omega = history_data[:, 3:5]

    f_vals = f_omega[:, 0]
    omega_vals = f_omega[:, 1]

    # 划分区域 20*20
    bins = 20
    hist, xedges, yedges = np.histogram2d(f_vals, omega_vals, bins=bins)

    # 计算每个区块中心点奖励
    x_centers = (xedges[:-1] + xedges[1:]) / 2
    y_centers = (yedges[:-1] + yedges[1:]) / 2

    grid_rewards = np.zeros((bins, bins))
    for i in range(bins):
        for j in range(bins):

            center_f = x_centers[i]
            center_omega = y_centers[j]

            deltaf = 0.1
            deltaOmegahh = 0.2
            maskf = (f_vals > center_f - deltaf) & (f_vals < center_f + deltaf)
            maskOmegahh = (omega_vals > center_omega - deltaOmegahh) & (omega_vals < center_omega + deltaOmegahh)

            if np.any(maskf):
                local_max_log_omega = np.max(omega_vals[maskf])
            else:
                local_max_log_omega = center_omega

            if np.any(maskOmegahh):
                local_max_log_f = np.max(f_vals[maskOmegahh])
                local_min_log_f = np.min(f_vals[maskOmegahh])
            else:
                local_max_log_f = center_f
                local_min_log_f = center_f

            # 相对奖励 ########################################################################################################
            reward_Omegahh = np.tanh((center_omega - local_max_log_omega) * np.pi / 3) * 10 + 10
            reward_f = np.tanh((center_f - local_max_log_f) * np.pi / 3) * 5 + 5 + np.tanh(
                (-center_f + local_min_log_f) * np.pi / 3) * 5 + 5

            # 探测器奖励  #####################################################################################################
            center_f_linear = 10 ** center_f
            center_omega_linear = 10 ** center_omega

            OmegahhBound = Bound.OmegaBound(f=center_f_linear)
            fBound = Bound.FBound(omega=center_omega_linear)

            if not np.isnan(fBound[1]) and not np.isnan(fBound[0]):
                flowStandard = fBound[0]
                fhighStandard = fBound[1]
                if center_f_linear < flowStandard:
                    rewardflow = np.tanh((center_f - np.log10(flowStandard)) * np.pi) * 5 + 5
                    rewardfex = rewardflow
                elif center_f_linear > fhighStandard:
                    rewardfhigh = np.tanh((-center_f + np.log10(fhighStandard)) * np.pi) * 5 + 5
                    rewardfex = rewardfhigh
                else:
                    rewardfex = 5
            else:
                rewardfex = 0

            if not np.isnan(OmegahhBound):
                OmegahhStandard = OmegahhBound
                if OmegahhBound > center_omega_linear:
                    rewardOmegahhex = np.tanh((center_omega - np.log10(OmegahhStandard)) * np.pi / 3) * 5 + 5
                else:
                    rewardOmegahhex = 5
            else:
                rewardOmegahhex = 0

            # 网格总奖励 ########################################################################################################
            # grid_rewards[i, j] = reward_Omegahh + rewardOmegahhex + rewardfex
            # grid_rewards[i, j] = rewardOmegahhex + rewardfex
            grid_rewards[i, j] = reward_Omegahh

    grid_rewards = np.clip(grid_rewards, 1e-5, None)

    # 随机比例
    random_ratio = np.clip(0.5 - (1 / np.pi) * np.arctan(decay_parameter * (len(history) - 1200) - 1 / np.sqrt(3)),
                           #######################！！！！！！！！！！！！！！！！
                           clip_min, clip_max)

    num_random = int(num_candidates * random_ratio)
    num_history = num_candidates - num_random

    ## 基于历史数据的变异生成 (来源标记为 1)
    if num_history > 0:
        x_idx = np.clip(np.digitize(f_vals, xedges) - 1, 0, hist.shape[0] - 1)
        y_idx = np.clip(np.digitize(omega_vals, yedges) - 1, 0, hist.shape[1] - 1)
        densities = hist[x_idx, y_idx]

        # 稀疏度得分############################################################################################################
        # sparsity_score = 1 / (densities ** (3/2) + 1)
        sparsity_score = 1 / (1 + np.log(densities))

        direction_score = grid_rewards[x_idx, y_idx]

        total_score = np.where(densities >= 1, direction_score * sparsity_score, 0)
        probs = total_score / np.sum(total_score)

        parent_indices = np.random.choice(len(history), size=num_history, p=probs, replace=True)
        parent_params = params[parent_indices]

        mutation_scale = np.array([0.05, 0.05, 0.1])
        noise = np.random.normal(loc=0.0, scale=mutation_scale, size=(num_history, 3))
        mutated_params = np.clip(parent_params + noise, low, high).astype(np.float32)
        mutated_sources = np.ones(num_history, dtype=np.int32)  # 1 表示从历史点选取
    else:
        mutated_params = np.empty((0, 3), dtype=np.float32)
        mutated_sources = np.empty((0,), dtype=np.int32)

    ## 纯随机生成 (来源标记为 0)
    random_params = np.random.uniform(low, high, size=(num_random, 3)).astype(np.float32)
    random_sources = np.zeros(num_random, dtype=np.int32)  # 0 表示随机抽取

    # 合并打乱
    mixed_candidates = np.vstack((mutated_params, random_params))
    mixed_sources = np.concatenate((mutated_sources, random_sources))

    perm = np.random.permutation(len(mixed_candidates))
    mixed_candidates = mixed_candidates[perm]
    mixed_sources = mixed_sources[perm]

    return mixed_candidates, mixed_sources


def sequential_find_initial_state(history):
    # 不断抽取候选点计算引力波，直到找到第一个成功相变点

    candidates, sources = generate_candidates_adaptive(history, num_candidates=5000)
    init_attempts = 0

    for state, src in zip(candidates, sources):
        init_attempts += 1
        log10g, log10v, log10lam = state
        g, v, lam = 10 ** log10g, 10 ** log10v, 10 ** log10lam

        try:
            model = GW.model(g=g, v=v, lam=lam, Xi=1)
            vw, Tp, Tc, alpha_h, alpha_tot, BetaH, kcol, ksw, fpeak, Omegahhpeak, NoPhaseTransition = model.GW_peak()

            if NoPhaseTransition == 0 and fpeak != 0 and Omegahhpeak != 0 and not np.isnan(fpeak) and not np.isnan(
                    Omegahhpeak):
                return state, fpeak, Omegahhpeak, init_attempts, int(src)
        except:
            continue

    # 若所有点均失败，返回一个完全随机的点，来源记为-1
    low = np.array([-2, 0, -5])
    high = np.array([0, 1, -1])
    return np.random.uniform(low, high).astype(np.float32), 1e-3, 1e-15, init_attempts + 1, -1


# 定义环境
class FunctionMaxEnv(gym.Env):
    def __init__(self):
        super().__init__()

        # 物理参数的上下界（用于 clip）
        self.param_low = np.array([-2, 0, -5], dtype=np.float32)
        self.param_high = np.array([0, 1, -1],
                                   dtype=np.float32)  ##############################################################

        # 状态空间
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(6,), dtype=np.float32
        )

        # 动作空间
        self.action_space = spaces.Box(
            low=np.array([-1 / 2, -1 / 2, -1 / 2]),
            high=np.array([1 / 2, 1 / 2, 1 / 2]),
            shape=(3,), dtype=np.float32
        )

        self.step_size = 0.1
        self.max_steps = 32
        self.steps = 0
        self.state = None
        self.episode = 0
        self.cumulative_reward = 0

        # 数据记录
        self.ArrayRecord_g = []
        self.ArrayRecord_v = []
        self.ArrayRecord_lam = []
        self.ArrayRecord_fpeak = []
        self.ArrayRecord_Omegahh = []
        self.ArrayRecord_alpha_h = []
        self.ArrayRecord_alpha = []
        self.ArrayRecord_betaH = []
        self.ArrayRecord_PTT = []
        self.ArrayRecord_Tc = []

        # 每个episode初始点尝试次数统计
        # # 初始点对数位置: [log10g, log10v, log10lam]
        # self.ArrayRecord_InitPos_log = []
        # 初始点位置: [g, v, lam]
        self.ArrayRecord_InitPos = []
        # 初始点来源: 0 = 随机抽取 (Random), 1 = 从历史点选取 (History), -1 = 保底随机 (Fallback)
        self.ArrayRecord_InitSource = []
        # 每个 episode 开始时寻找初始点的尝试次数
        self.ArrayRecord_InitAttempts = []
        # 每个 episode 中 PPO 搜索的尝试次数
        self.ArrayRecord_PPOAttempts = []
        # 每个 episode 的总尝试次数 (InitAttempts + PPOAttempts)
        self.ArrayRecord_TotalAttempts = []
        # ========================================================

        self.ArrayOmegahh = []
        self.ArrayFpeak = []

        ################################### 画图初始化
        plt.ion()
        self.fig, self.ax = plt.subplots()
        self.ax.set_xlim(-10, 2)
        self.ax.set_ylim(-30, -5)
        Bound.CurveBound(
            self.ax, color="red", linewidth=1, linestyle="--", label="Experimental bound"
        )
        self.ax.legend()
        self.dots = self.ax.scatter([], [], s=15, marker='+', linewidths=1)
        self.colors = []
        plt.show()
        plt.pause(0.1)
        ###################################

    def evaluate_physics(self, log10g, log10v, log10lam):
        # """调用物理模型并返回结果，处理异常"""
        g, v, lam = 10 ** log10g, 10 ** log10v, 10 ** log10lam
        try:
            model = GW.model(g=g, v=v, lam=lam, Xi=1)
            vw, Tp, Tc, alpha_h, alpha_tot, BetaH, kcol, ksw, fpeak, Omegahhpeak, NoPhaseTransition = model.GW_peak()
            return alpha_h, alpha_tot, BetaH, Tp, Tc, fpeak, Omegahhpeak, NoPhaseTransition
        except Exception as e:
            # print(f"Calculation failed for g={g}, v={v}, lam={lam}: {e}")
            return 0, 0, 0, 0, 0, 0, 0, -1

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.ArrayRecord_g.append(np.full(self.max_steps, np.nan))
        self.ArrayRecord_v.append(np.full(self.max_steps, np.nan))
        self.ArrayRecord_lam.append(np.full(self.max_steps, np.nan))
        self.ArrayRecord_fpeak.append(np.full(self.max_steps, np.nan))
        self.ArrayRecord_Omegahh.append(np.full(self.max_steps, np.nan))
        self.ArrayRecord_alpha.append(np.full(self.max_steps, np.nan))
        self.ArrayRecord_alpha_h.append(np.full(self.max_steps, np.nan))
        self.ArrayRecord_betaH.append(np.full(self.max_steps, np.nan))
        self.ArrayRecord_PTT.append(np.full(self.max_steps, np.nan))
        self.ArrayRecord_Tc.append(np.full(self.max_steps, np.nan))

        print(f"Episode {self.episode + 1}: 搜索初始点...")

        global GLOBAL_HISTORY
        initial_params, initial_fpeak, initial_omegahh, init_attempts, init_source = sequential_find_initial_state(
            GLOBAL_HISTORY
        )

        log10g, log10v, log10lam = initial_params
        g_init, v_init, lam_init = 10 ** log10g, 10 ** log10v, 10 ** log10lam

        log_fpeak = np.log10(initial_fpeak)
        log_omegahhpeak = np.log10(initial_omegahh)

        # 记录本次 episode 的初始点统计信息
        # self.ArrayRecord_InitPos_log.append(
        #     np.array([log10g, log10v, log10lam], dtype=np.float32)
        # )
        self.ArrayRecord_InitPos.append(
            np.array([g_init, v_init, lam_init], dtype=np.float32)
        )
        self.ArrayRecord_InitSource.append(init_source)
        self.ArrayRecord_InitAttempts.append(init_attempts)
        self.ArrayRecord_PPOAttempts.append(0)
        self.ArrayRecord_TotalAttempts.append(init_attempts)

        source_name = "历史点变异(History)" if init_source == 1 else (
            "随机抽取(Random)" if init_source == 0 else "保底随机(Fallback)")
        print(
            f"Episode {self.episode + 1} 初始点信息: 来源={source_name} | 选点尝试次数={init_attempts} | "
            f"位置(log10g, log10v, log10lam)=[{log10g:.3f}, {log10v:.3f}, {log10lam:.3f}]"
        )
        # ====================================================================

        GLOBAL_HISTORY.append([log10g, log10v, log10lam, log_fpeak, log_omegahhpeak])

        # 计算初始状态
        alpha_h, alpha_tot, BetaH, Tp, Tc, fpeak, Omegahhpeak, PT_status = self.evaluate_physics(log10g, log10v,
                                                                                                 log10lam)
        print("fpeak", fpeak, "Omegahhpeak", Omegahhpeak)

        # 初始化局部最大最小值
        local_max_log_omega = log_omegahhpeak
        local_max_log_f = log_fpeak
        local_min_log_f = log_fpeak

        if PT_status == 0 and fpeak != 0 and Omegahhpeak != 0 and not np.isnan(fpeak) and not np.isnan(Omegahhpeak):

            if len(self.ArrayFpeak) > 0:
                hist_f = np.array(self.ArrayFpeak)
                hist_omega = np.array(self.ArrayOmegahh)

                deltaf = 0.1  # 设定滑动窗口区间
                deltaOmegahh = 0.2
                maskf = (hist_f > log_fpeak - deltaf) & (hist_f < log_fpeak + deltaf)
                maskOmegahh = (hist_omega > log_omegahhpeak - deltaOmegahh) & (
                        hist_omega < log_omegahhpeak + deltaOmegahh)

                if np.any(maskf):
                    local_max_log_omega = np.max(hist_omega[maskf])
                else:
                    local_max_log_omega = log_omegahhpeak
                if np.any(maskOmegahh):
                    local_max_log_f = np.max(hist_f[maskOmegahh])
                    local_min_log_f = np.min(hist_f[maskOmegahh])
                else:
                    local_max_log_f = log_fpeak
                    local_min_log_f = log_fpeak
            else:
                local_max_log_omega = log_omegahhpeak
                local_max_log_f = log_fpeak
                local_min_log_f = log_fpeak
            # ============================================

        # 拼装初始状态
        self.state = np.array([log10g, log10v, log10lam, log_fpeak, log_omegahhpeak, local_max_log_omega],
                              dtype=np.float32)

        self.episode += 1
        self.steps = 0
        self.cumulative_reward = 0

        return self.state, {}

    def step(self, action):
        # 状态空间的前三维更新
        new_params = self.state[:3] + self.step_size * action
        new_params = np.clip(new_params, self.param_low, self.param_high)
        log10g, log10v, log10lam = new_params
        g, v, lam = 10 ** log10g, 10 ** log10v, 10 ** log10lam

        alpha_h, alpha_tot, BetaH, Tp, Tc, fpeak, Omegahhpeak, PT_status = self.evaluate_physics(log10g, log10v,
                                                                                                 log10lam)
        self.ArrayRecord_PPOAttempts[self.episode - 1] += 1
        self.ArrayRecord_TotalAttempts[self.episode - 1] += 1

        mA = g * v
        PTT = Tp / mA

        # 默认的无效值
        log_fpeak = 0
        log_omegahhpeak = 0
        local_max_log_omega = 0
        local_max_log_f = 0
        local_min_log_f = 0
        reward = 0

        # 状态更新
        if PT_status == 0 and fpeak != 0 and Omegahhpeak != 0 and not np.isnan(fpeak) and not np.isnan(Omegahhpeak):
            log_fpeak = np.log10(fpeak)
            log_omegahhpeak = np.log10(Omegahhpeak)

            # ==============================================
            global GLOBAL_HISTORY
            GLOBAL_HISTORY.append([log10g, log10v, log10lam, log_fpeak, log_omegahhpeak])

            # 滑动窗口查找参考值
            if len(self.ArrayFpeak) > 0:
                hist_f = np.array(self.ArrayFpeak)
                hist_omega = np.array(self.ArrayOmegahh)

                deltaf = 0.1  # 设定滑动窗口区间
                deltaOmegahh = 0.2
                maskf = (hist_f > log_fpeak - deltaf) & (hist_f < log_fpeak + deltaf)
                maskOmegahh = (hist_omega > log_omegahhpeak - deltaOmegahh) & (
                        hist_omega < log_omegahhpeak + deltaOmegahh)

                if np.any(maskf):
                    local_max_log_omega = np.max(hist_omega[maskf])
                else:
                    local_max_log_omega = log_omegahhpeak
                if np.any(maskOmegahh):
                    local_max_log_f = np.max(hist_f[maskOmegahh])
                    local_min_log_f = np.min(hist_f[maskOmegahh])
                else:
                    local_max_log_f = log_fpeak
                    local_min_log_f = log_fpeak
            else:
                local_max_log_omega = log_omegahhpeak
                local_max_log_f = log_fpeak
                local_min_log_f = log_fpeak
            # ============================================

            # 相对奖励 ##########################################################################################################
            reward_Omegahh = np.tanh((log_omegahhpeak - local_max_log_omega) * np.pi / 3) * 10 + 10
            reward_f = np.tanh((log_fpeak - local_max_log_f) * np.pi / 3) * 5 + 5 + np.tanh(
                (- log_fpeak + local_min_log_f) * np.pi / 3) * 5 + 5

            # 探测器奖励 #########################################################################################################
            OmegahhBound = Bound.OmegaBound(f=fpeak)
            fBound = Bound.FBound(omega=Omegahhpeak)

            if not np.isnan(fBound[1]) and not np.isnan(fBound[0]):
                flowStandard = fBound[0]
                fhighStandard = fBound[1]
                if fpeak < flowStandard:
                    rewardflow = np.tanh((log_fpeak - np.log10(flowStandard)) * np.pi) * 5 + 5
                    rewardfex = rewardflow
                elif fpeak > fhighStandard:
                    rewardfhigh = np.tanh((-log_fpeak + np.log10(fhighStandard)) * np.pi) * 5 + 5
                    rewardfex = rewardfhigh
                else:
                    rewardfex = 5
            else:
                rewardfex = 0

            if not np.isnan(OmegahhBound):
                OmegahhStandard = OmegahhBound
                if OmegahhBound > Omegahhpeak:
                    rewardOmegahhex = np.tanh((log_omegahhpeak - np.log10(OmegahhStandard)) * np.pi / 3) * 5 + 5
                else:
                    rewardOmegahhex = 5
            else:
                rewardOmegahhex = 0
            #####################################################################################################################
            # reward=reward_Omegahh + rewardOmegahhex + rewardfex
            # reward =  rewardOmegahhex + rewardfex
            reward = reward_Omegahh

            # 记录数据
            self.ArrayFpeak.append(log_fpeak)
            self.ArrayOmegahh.append(log_omegahhpeak)

            self.ArrayRecord_g[self.episode - 1][self.steps] = g
            self.ArrayRecord_v[self.episode - 1][self.steps] = v
            self.ArrayRecord_lam[self.episode - 1][self.steps] = lam
            self.ArrayRecord_fpeak[self.episode - 1][self.steps] = fpeak
            self.ArrayRecord_Omegahh[self.episode - 1][self.steps] = Omegahhpeak
            self.ArrayRecord_alpha[self.episode - 1][self.steps] = alpha_tot
            self.ArrayRecord_alpha_h[self.episode - 1][self.steps] = alpha_h
            self.ArrayRecord_betaH[self.episode - 1][self.steps] = BetaH
            self.ArrayRecord_PTT[self.episode - 1][self.steps] = PTT
            self.ArrayRecord_Tc[self.episode - 1][self.steps] = Tc

            ########################### 画图
            if Tp / mA <= 0.2:
                print(f"[Tp: {Tp} | mA: {mA}  | blue dot]")
                self.dots.set_color('blue')
            elif Tp / mA > 0.2:
                print(f"[Tp: {Tp} | mA: {mA}  | orange dot]")
                self.dots.set_color('orange')
            # 根据条件判断颜色并添加到颜色列表
            current_color = 'blue' if Tp / mA <= 0.2 else 'orange'
            self.colors.append(current_color)
            # 更新 scatter 对象
            points = np.c_[self.ArrayFpeak, self.ArrayOmegahh]
            self.dots.set_offsets(points)
            self.dots.set_color(self.colors)
            plt.pause(0.1)
            #####################################

            print(f"Valid Point: log10fpeak={log_fpeak:.2f}, log10Omegahhpeak={log_omegahhpeak:.2f}, PTT={PTT:.2f}")
        else:
            reward = -1

        self.state = np.array([log10g, log10v, log10lam, log_fpeak, log_omegahhpeak, local_max_log_omega],
                              dtype=np.float32)
        self.cumulative_reward += reward
        self.steps += 1
        truncated = (self.steps >= self.max_steps)
        terminated = False

        info = {
            "g": g, "v": v, "lam": lam,
            "reward": reward,
            "return": self.cumulative_reward,
            "fpeak": fpeak, "Omegahh": Omegahhpeak,
            "init_source": self.ArrayRecord_InitSource[self.episode - 1],
            "init_attempts": self.ArrayRecord_InitAttempts[self.episode - 1],
            "ppo_attempts": self.ArrayRecord_PPOAttempts[self.episode - 1],
            "total_attempts": self.ArrayRecord_TotalAttempts[self.episode - 1]
        }

        print(f"[Ep {self.episode:03d} | Step {self.steps:02d} ]: reward = {reward:.2f}")
        return self.state, reward, terminated, truncated, info


# ==========================================
# 迁移学习
# ==========================================
if __name__ == "__main__":
    raw_env = FunctionMaxEnv()

    # -------------------------------------------------------------
    PREV_MODEL_DIR = "X:\\data from apps\\pycharm\\projects\\PPOGW\\results_20261114-11_26_single_core"
    model_path = os.path.join(PREV_MODEL_DIR, "ppo_model.zip")
    vec_norm_path = os.path.join(PREV_MODEL_DIR, "vec_normalize_final.pkl")

    # 构建环境并加载旧的归一化数据
    env = DummyVecEnv([lambda: raw_env])
    if os.path.exists(vec_norm_path):
        env = VecNormalize.load(vec_norm_path, env)
        env.training = True
        env.norm_reward = True
        print(f"成功加载预训练环境归一化数据: {vec_norm_path}")
    else:
        print(f"【警告】找不到 {vec_norm_path}，将初始化全新环境")
        env = VecNormalize(env, norm_obs=True, norm_reward=True)

    current_time = time.strftime("%Y%m%d-%H_%M")
    output_dir = f"results_{current_time}_single_core"
    os.makedirs(output_dir, exist_ok=True)
    model_log_dir = os.path.join(output_dir, "model_checkpoints")
    os.makedirs(model_log_dir, exist_ok=True)
    new_logger = configure(output_dir, ["stdout", "csv", "tensorboard"])

    checkpoint_callback = CheckpointCallback(
        save_freq=128,
        save_path=model_log_dir,
        name_prefix="ppo_rollout",
        save_replay_buffer=False,
        save_vecnormalize=True
    )

    # 加载预训练模型
    if os.path.exists(model_path):
        custom_objects = {"learning_rate": 2e-4}
        model = PPO.load(model_path, env=env, custom_objects=custom_objects)
        print(f"成功加载预训练模型: {model_path}")
    else:
        raise FileNotFoundError(f"找不到预训练模型文件: {model_path}，请检查路径。")

    model.set_logger(new_logger)

    # 继续训练
    print("\n=======================================================")
    print(" 迁移训练 ")
    print("=======================================================\n")
    model.learn(total_timesteps=32 * 80, callback=checkpoint_callback)

    # 保存数据
    n_episode = raw_env.episode
    np.save(os.path.join(output_dir, "ArrayRecord_g.npy"), np.column_stack(raw_env.ArrayRecord_g))
    np.save(os.path.join(output_dir, "ArrayRecord_v.npy"), np.column_stack(raw_env.ArrayRecord_v))
    np.save(os.path.join(output_dir, "ArrayRecord_lam.npy"), np.column_stack(raw_env.ArrayRecord_lam))
    np.save(os.path.join(output_dir, "ArrayRecord_fpeak.npy"), np.column_stack(raw_env.ArrayRecord_fpeak))
    np.save(os.path.join(output_dir, "ArrayRecord_Omegahh.npy"), np.column_stack(raw_env.ArrayRecord_Omegahh))
    np.save(os.path.join(output_dir, "ArrayRecord_alpha.npy"), np.column_stack(raw_env.ArrayRecord_alpha))
    np.save(os.path.join(output_dir, "ArrayRecord_alpha_h.npy"), np.column_stack(raw_env.ArrayRecord_alpha_h))
    np.save(os.path.join(output_dir, "ArrayRecord_betaH.npy"), np.column_stack(raw_env.ArrayRecord_betaH))
    np.save(os.path.join(output_dir, "ArrayRecord_PTT.npy"), np.column_stack(raw_env.ArrayRecord_PTT))
    np.save(os.path.join(output_dir, "ArrayRecord_Tc.npy"), np.column_stack(raw_env.ArrayRecord_Tc))
    np.save(os.path.join(output_dir, "ArrayRecord_InitPos_linear.npy"), np.vstack(raw_env.ArrayRecord_InitPos))
    np.save(os.path.join(output_dir, "ArrayRecord_InitSource.npy"), np.array(raw_env.ArrayRecord_InitSource))
    np.save(os.path.join(output_dir, "ArrayRecord_InitAttempts.npy"), np.array(raw_env.ArrayRecord_InitAttempts))
    np.save(os.path.join(output_dir, "ArrayRecord_PPOAttempts.npy"), np.array(raw_env.ArrayRecord_PPOAttempts))
    np.save(os.path.join(output_dir, "ArrayRecord_TotalAttempts.npy"), np.array(raw_env.ArrayRecord_TotalAttempts))

    # 转换为 CSV
    csv_path = os.path.join(output_dir, "Episode_Summary.csv")
    with open(csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Episode",
            "Init_Source_Code",  # 0: Random, 1: History, -1: Fallback
            "Init_Source_Label",  # 文字标签 (random / history)
            "Init_Attempts",  # 初始选点尝试次数
            "PPO_Attempts",  # PPO 搜索尝试次数
            "Episode_Total_Attempts",  # 本局总尝试次数 (Init + PPO)
            "Init_g",
            "Init_v",
            "Init_lam",
        ])
        for ep_idx in range(n_episode):
            src_code = raw_env.ArrayRecord_InitSource[ep_idx]
            src_label = "history" if src_code == 1 else ("random" if src_code == 0 else "fallback_random")
            pos = raw_env.ArrayRecord_InitPos[ep_idx]
            writer.writerow([
                ep_idx + 1,
                src_code,
                src_label,
                raw_env.ArrayRecord_InitAttempts[ep_idx],
                raw_env.ArrayRecord_PPOAttempts[ep_idx],
                raw_env.ArrayRecord_TotalAttempts[ep_idx],
                pos[0], pos[1], pos[2]
            ])

        writer.writerow([
            "TOTAL",
            "-",
            f"Random:{raw_env.ArrayRecord_InitSource.count(0)} / History:{raw_env.ArrayRecord_InitSource.count(1)}",
            np.sum(raw_env.ArrayRecord_InitAttempts),
            np.sum(raw_env.ArrayRecord_PPOAttempts),
            np.sum(raw_env.ArrayRecord_TotalAttempts),
            "-", "-", "-"
        ])

    model.save(os.path.join(output_dir, "ppo_model_v_1_to_10"))
    env.save(os.path.join(output_dir, "vec_normalize_final.pkl"))
    print(f"训练完成，所有文件已保存至: {os.path.abspath(output_dir)}")
    print(
        f"全局统计汇总 -> 总初始选点尝试: {np.sum(raw_env.ArrayRecord_InitAttempts)} 次 | "
        f"总PPO搜索尝试: {np.sum(raw_env.ArrayRecord_PPOAttempts)} 次 | "
        f"总计物理评估尝试: {np.sum(raw_env.ArrayRecord_TotalAttempts)} 次"
    )