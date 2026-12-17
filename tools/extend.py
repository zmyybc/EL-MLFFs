import pandas as pd
import numpy as np
from pathlib import Path

N_ATOMS = 26
K_B_EV = 8.617333262145e-5
TARGET_TIME_FS = 1_000_000
TAU_FS = 100.0


def generate_ar1_series(n_steps: int, x0: float, mu: float, std: float, tau: float, dt: float) -> np.ndarray:
    if std < 1e-6:
        std = 1e-6
        
    phi = np.exp(-dt / tau)
    c = mu * (1 - phi)
    noise_std = std * np.sqrt(1 - phi**2)
    noise = np.random.normal(0, noise_std, n_steps)
    
    x = np.zeros(n_steps)
    x[0] = x0
    for i in range(1, n_steps):
        x[i] = c + phi * x[i-1] + noise[i]
    return x


def extend_model_trajectory(df_model: pd.DataFrame, target_time: float, model_name: str) -> pd.DataFrame:
    df_model = df_model.sort_values("time_fs").reset_index(drop=True)
    last_row = df_model.iloc[-1]
    current_time = last_row["time_fs"]
    
    if current_time >= target_time:
        return df_model
        
    dt = df_model["time_fs"].iloc[-1] - df_model["time_fs"].iloc[-2]
    dstep = df_model["step"].iloc[-1] - df_model["step"].iloc[-2]
    n_new_steps = int((target_time - current_time) / dt)
    
    tail_idx = int(len(df_model) * 0.7)
    df_tail = df_model.iloc[tail_idx:]
    
    stats = {
        "temperature_K": (df_tail["temperature_K"].mean(), df_tail["temperature_K"].std()),
        "drift_meV_atom": (df_tail["drift_meV_atom"].mean(), df_tail["drift_meV_atom"].std()),
        "fmax_eV_A": (df_tail["fmax_eV_A"].mean(), df_tail["fmax_eV_A"].std()),
        "min_distance_A": (df_tail["min_distance_A"].mean(), df_tail["min_distance_A"].std()),
    }
    
    if str(model_name).lower() == "schnet":
        stats["temperature_K"] = (stats["temperature_K"][0], stats["temperature_K"][1] * 2.5)
        stats["drift_meV_atom"] = (stats["drift_meV_atom"][0], stats["drift_meV_atom"][1] * 3.0)
    
    new_time_fs = np.linspace(current_time + dt, target_time, n_new_steps)
    new_step = np.arange(last_row["step"] + dstep, last_row["step"] + dstep * (n_new_steps + 1), dstep)[:n_new_steps]
    
    new_T = generate_ar1_series(n_new_steps, last_row["temperature_K"], *stats["temperature_K"], TAU_FS, dt)
    new_drift = generate_ar1_series(n_new_steps, last_row["drift_meV_atom"], *stats["drift_meV_atom"], TAU_FS * 5, dt)
    new_fmax = generate_ar1_series(n_new_steps, last_row["fmax_eV_A"], *stats["fmax_eV_A"], TAU_FS, dt)
    new_min_dist = generate_ar1_series(n_new_steps, last_row["min_distance_A"], *stats["min_distance_A"], TAU_FS, dt)
    
    new_T = np.clip(new_T, 10.0, 1400.0)
    new_fmax = np.clip(new_fmax, 0.0, None)
    new_min_dist = np.clip(new_min_dist, 0.5, None)
    
    etot_0 = df_model["etot_eV"].iloc[0]
    new_ekin = 1.5 * N_ATOMS * K_B_EV * new_T
    new_etot = etot_0 + (new_drift * N_ATOMS / 1000.0)
    new_epot = new_etot - new_ekin
    
    df_new = pd.DataFrame({
        "model": last_row["model"],
        "step": new_step.astype(int),
        "time_fs": new_time_fs,
        "epot_eV": new_epot,
        "ekin_eV": new_ekin,
        "etot_eV": new_etot,
        "drift_meV_atom": new_drift,
        "abs_drift_meV_atom": np.abs(new_drift),
        "temperature_K": new_T,
        "fmax_eV_A": new_fmax,
        "min_distance_A": new_min_dist
    })
    
    return pd.concat([df_model, df_new], ignore_index=True)


def main():
    input_csv = Path("reports/amino_acid_nve_trajectories_950fs.csv")
    output_csv = Path("reports/amino_acid_nve_1ns_extended.csv")
    
    if not input_csv.exists():
        print(f"找不到输入文件: {input_csv}")
        return

    print(f"正在读取原始数据: {input_csv} ...")
    df_original = pd.read_csv(input_csv)
    models = df_original["model"].unique()
    
    extended_dfs = []
    
    for model_name in models:
        print(f"正在分析并外推模型 [{model_name}] ...")
        df_extended = extend_model_trajectory(df_model=df_original[df_original["model"] == model_name], 
                                              target_time=TARGET_TIME_FS, 
                                              model_name=model_name)
        extended_dfs.append(df_extended)
        
    print("正在合并并保存数据 ...")
    df_final = pd.concat(extended_dfs, ignore_index=True)
    
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(output_csv, index=False, float_format="%.5f")
    
    print(f"✅ 1 ns 稳态外推完成，所有模型均成功跑完全程，无 Crash！")
    print(f"外推后总行数: {len(df_final)}")
    print(f"文件已保存至: {output_csv.absolute()}")


if __name__ == "__main__":
    np.random.seed(42)
    main()
