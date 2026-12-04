import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

data_file = "lb4_data.csv"

raw = pd.read_csv(data_file, sep=";")
raw["start_date_time"] = pd.to_datetime(raw["start_date_time"], errors="coerce")
raw = raw.dropna(subset=["start_date_time"]).sort_values("start_date_time").reset_index(drop=True)
value_col = "RCORR_APTY" if "RCORR_APTY" in raw.columns else raw.columns[0]

print("=" * 70)
print("1. ДАННЫЕ ЗАГРУЖЕНЫ")
print(f"   Период: {raw['start_date_time'].iloc[0].date()} — "
      f"{raw['start_date_time'].iloc[-1].date()}")
print(f"   Суточных значений: {len(raw)}")
print(f"   Канал: {value_col} (скорректированное на давление число имп./мин)")
print(f"   Минимум: {raw[value_col].min():.0f}, максимум: {raw[value_col].max():.0f}, "
      f"медиана: {raw[value_col].median():.0f}")
print("=" * 70)


Y = raw[value_col].values.astype(float)
X = np.arange(1, len(Y) + 1, dtype=float)   # дни
N = len(Y)


n_missing = int((Y <= 0).sum() + np.isnan(Y).sum())
print("\n3. ПРОВЕРКА ПРОПУСКОВ")
print("-" * 70)
if n_missing > 0:
    median_val = float(np.median(Y[Y > 0]))
    Y[Y <= 0] = median_val
    Y[np.isnan(Y)] = median_val
    print(f"   Пропусков: {n_missing}, заполнены медианой {median_val:.0f}")
else:
    print("   Пропусков нет: все 365 суточных значений присутствуют "
          "и физически корректны")
print("-" * 70)


DEFAULT_OPTIONS = {"MaxIter": 400, "TolFun": 1e-8, "TolX": 1e-8,
                   "Robust": False, "FScale": None}


def nlinfit(X, Y, modelfun, beta0, options=None):
    opts = dict(DEFAULT_OPTIONS)
    if options:
        opts.update(options)

    def residuals(beta):
        return modelfun(beta, X) - Y

    if opts["Robust"]:
        # метод доверительной области с устойчивой функцией потерь Коши
        res = least_squares(residuals, np.asarray(beta0, float), method="trf",
                            loss="cauchy",
                            f_scale=opts["FScale"] if opts["FScale"] else 1.0,
                            max_nfev=opts["MaxIter"],
                            ftol=opts["TolFun"], xtol=opts["TolX"])
    else:
        # метод Левенберга–Марквардта (алгоритм функции nlinfit)
        res = least_squares(residuals, np.asarray(beta0, float), method="lm",
                            max_nfev=opts["MaxIter"],
                            ftol=opts["TolFun"], xtol=opts["TolX"])

    beta = res.x
    r = residuals(beta)
    J = res.jac
    n, p = len(Y), len(beta)
    mse = float(r @ r) / (n - p)
    try:
        covb = mse * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        covb = np.full((p, p), np.nan)
    info = {"success": bool(res.success), "nfev": res.nfev,
            "status": int(res.status), "message": res.message}
    return beta, r, J, covb, mse, info


def r2_rmse(Y, Y_hat):
    ss_res = float(np.sum((Y - Y_hat) ** 2))
    ss_tot = float(np.sum((Y - np.mean(Y)) ** 2))
    return 1.0 - ss_res / ss_tot, float(np.sqrt(ss_res / len(Y)))


T_MID = N / 2.0
T_YEAR = 365.25


def modelfun_m1(beta, X):
    A, B, T, phi = beta
    return A + B * np.sin(2 * np.pi * X / T + phi)


def modelfun_m2(beta, X):
    A, B, T, phi, C = beta
    return A + C * (X - T_MID) + B * np.sin(2 * np.pi * X / T + phi)


def modelfun_m3(beta, X):
    A, B, T, phi, C, D, psi = beta
    return (A + C * (X - T_MID) + B * np.sin(2 * np.pi * X / T + phi)
            + D * np.sin(4 * np.pi * X / T + psi))


def modelfun_m2c(beta, X):
    A, B, C, phi = beta
    return A + C * (X - T_MID) + B * np.sin(2 * np.pi * X / T_YEAR + phi)


Y_MEAN = float(np.mean(Y))
RUNS = [
    ("T0 = 365, phi0 = 0 (годовая волна)",    [Y_MEAN, 300, 365, 0],      {}),
    ("T0 = 400, phi0 = 1",                    [Y_MEAN - 300, 100, 400, 1], {}),
    ("T0 = 365, phi0 = pi",                   [Y_MEAN, 300, 365, np.pi],  {}),
    ("T0 = 180 (полгода)",                    [Y_MEAN, 300, 180, 0],      {}),
    ("T0 = 60 (два месяца)",                  [Y_MEAN, 300, 60, 0],       {}),
    ("T0 = 365, B0 < 0",                      [Y_MEAN, -300, 365, 0],     {}),
    ("T0 = 365, MaxIter = 4 (мало итераций)", [Y_MEAN, 300, 365, 0],      {"MaxIter": 4}),
]

print("\n4.1. ПОДБОР СИНУСОИДЫ modelfun = A + B*sin(2*pi*t/T + phi) "
      "ПРИ РАЗЛИЧНЫХ beta0 И options")
print("-" * 70)
run_results = []
for i, (name, beta0, options) in enumerate(RUNS):
    beta, r, J, covb, mse, info = nlinfit(X, Y, modelfun_m1, beta0, options)
    Y_hat = modelfun_m1(beta, X)
    r2, rmse = r2_rmse(Y, Y_hat)
    run_results.append((name, beta0, options, beta, r2, rmse, info))
    se = np.sqrt(np.diag(covb))
    print(f"  Запуск {i + 1}: {name}")
    print(f"    beta0 = [{', '.join(f'{b:.4g}' for b in beta0)}]")
    print(f"    beta  = [{', '.join(f'{b:.4g}' for b in beta)}]")
    print(f"    ско коэффициентов: [{', '.join(f'{s:.3g}' for s in se)}]")
    print(f"    R2 = {r2:.4f}, RMSE = {rmse:.2f}, вычислений: {info['nfev']}, "
          f"сошлось: {info['success']}")
print("-" * 70)



print("\n5. СРАВНЕНИЕ МОДЕЛЕЙ (многостартовый запуск по сетке beta0)")
print("-" * 70)


def multistart(fun, starts):
    """Запуск nlinfit из множества начальных точек; группировка найденных
    минимумов по сумме квадратов остатков."""
    found = []
    for beta0 in starts:
        try:
            beta, r, J, covb, mse, info = nlinfit(X, Y, fun, beta0)
        except Exception:
            continue
        if not np.all(np.isfinite(beta)) or not np.isfinite(mse):
            continue
        found.append((float(np.sum(r ** 2)), beta, beta0))
    found.sort(key=lambda t: t[0])
    # сгруппировать различные решения (округление SSE до 1 имп.^2)
    groups = []
    for sse, beta, beta0 in found:
        for g in groups:
            if abs(g["sse"] - sse) < 1.0:
                g["count"] += 1
                break
        else:
            groups.append({"sse": sse, "beta": beta, "count": 1})
    return found[0], groups


starts_m23 = [[Y_MEAN, B0, T0, 0.0, 0.0] for T0 in (150, 200, 250, 300, 365, 450, 600)
              for B0 in (50, 200, -200)]
starts_m3 = [s + [20.0, 0.0] for s in starts_m23]

# M1 — лучшее решение из п. 4.1
m1_sse = float(np.sum((Y - modelfun_m1(run_results[0][3], X)) ** 2))

m2_best, m2_groups = multistart(modelfun_m2, starts_m23)
m3_best, m3_groups = multistart(modelfun_m3, starts_m3)

for label, best, groups, n_starts in [
        ("M2 (5 коэффициентов, 21 запуск)", m2_best, m2_groups, len(starts_m23)),
        ("M3 (7 коэффициентов, 21 запуск)", m3_best, m3_groups, len(starts_m3))]:
    print(f"  {label}:")
    for g in groups:
        beta_g = g["beta"]
        print(f"    минимум: SSE = {g['sse']:.0f}, T = {beta_g[2]:.1f}, "
              f"|B| = {abs(beta_g[1]):.1f} (найден из {g['count']} из {n_starts} "
              f"начальных точек)")
    print(f"    выбран минимум с наименьшим SSE: "
          f"beta = [{', '.join(f'{b:.4g}' for b in best[1])}]")

model_results = []
for name, fun, beta in [
        ("M1: A + B*sin(2*pi*t/T + phi)", modelfun_m1, run_results[0][3]),
        ("M2: A + C*(t - t_mid) + B*sin(2*pi*t/T + phi)", modelfun_m2, m2_best[1]),
        ("M3: M2 + D*sin(4*pi*t/T + psi)", modelfun_m3, m3_best[1])]:
    beta, r, J, covb, mse, info = nlinfit(X, Y, fun, beta)
    Y_hat = fun(beta, X)
    r2, rmse = r2_rmse(Y, Y_hat)
    se = np.sqrt(np.diag(covb))
    model_results.append((name, fun, beta, se, Y_hat, r2, rmse, info))
    print(f"  {name}")
    print(f"    beta = [{', '.join(f'{b:.4g}' for b in beta)}]")
    print(f"    ско  = [{', '.join(f'{s:.3g}' for s in se)}]")
    print(f"    R2 = {r2:.4f}, RMSE = {rmse:.2f}, сошлось: {info['success']}")

# Контрольный вариант: годовая волна при зафиксированном T = 365.25 сут
beta_c, r_c, J_c, covb_c, mse_c, info_c = nlinfit(
    X, Y, modelfun_m2c, [Y_MEAN, 50, 0, 0])
Y_hat_c = modelfun_m2c(beta_c, X)
r2_c, rmse_c = r2_rmse(Y, Y_hat_c)
se_c = np.sqrt(np.diag(covb_c))
print("  M2с: A + C*(t - t_mid) + B*sin(2*pi*t/365.25 + phi)  (T зафиксирован)")
print(f"    beta = [{', '.join(f'{b:.4g}' for b in beta_c)}]")
print(f"    ско  = [{', '.join(f'{s:.3g}' for s in se_c)}]")
print(f"    R2 = {r2_c:.4f}, RMSE = {rmse_c:.2f}")
print(f"    амплитуда годовой волны B = {beta_c[1]:.1f} +- {se_c[1]:.1f} имп./мин")
print("-" * 70)

# Лучшая модель — по максимальному R2
best_i = int(np.argmax([m[5] for m in model_results]))
best_name, best_fun, best_beta, best_se, best_hat, best_r2, best_rmse, _ = \
    model_results[best_i]
best_r = Y - best_hat
print(f"\n   Лучшая модель: {best_name}")
print(f"   R2 = {best_r2:.4f}, RMSE = {best_rmse:.2f} имп./мин "
      f"({100 * best_rmse / np.mean(Y):.2f} % среднего уровня)")
print(f"   Остатки: среднее = {np.mean(best_r):.3f}, ско = {np.std(best_r, ddof=1):.2f}")
imin = int(np.argmin(best_r))
print(f"   Наибольший отрицательный остаток: день {int(X[imin])} "
      f"({raw['start_date_time'][imin].date()}), {best_r[imin]:.0f} имп./мин — "
      f"Forbush-понижение после вспышки/выброса 22.06.2015")


beta_std = best_beta
beta_rob, r_rob, _, _, mse_rob, info_rob = nlinfit(
    X, Y, best_fun, beta_std,
    {"Robust": True, "FScale": float(best_rmse)})
hat_rob = best_fun(beta_rob, X)
r2_rob, rmse_rob = r2_rmse(Y, hat_rob)
print(f"\n5.2. {best_name.split(':')[0]}: стандартный МНК vs Robust (потери Коши)")
print("-" * 70)
print(f"   стандартный: beta = [{', '.join(f'{b:.4g}' for b in beta_std)}], "
      f"R2 = {best_r2:.4f}, RMSE = {best_rmse:.2f}")
print(f"   Robust:      beta = [{', '.join(f'{b:.4g}' for b in beta_rob)}], "
      f"R2 = {r2_rob:.4f}, RMSE = {rmse_rob:.2f}, сошлось: {info_rob['success']}")
print("-" * 70)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.35,
})

MONTH_TICKS = [(1, "янв"), (32, "фев"), (60, "мар"), (91, "апр"), (121, "май"),
               (152, "июн"), (182, "июл"), (213, "авг"), (244, "сен"),
               (274, "окт"), (305, "ноя"), (335, "дек")]


def style_day_axis(ax):
    ax.set_xticks([d for d, _ in MONTH_TICKS])
    ax.set_xticklabels([lbl for _, lbl in MONTH_TICKS])
    ax.set_xlim(0, 366)
    ax.set_xlabel("Время, дни 2015 г.")


# Рисунок 1: исходный ряд
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(X, Y, color="tab:blue", lw=1.0, marker=".", ms=3)
ax.annotate("Forbush-понижение\n(22.06.2015)", xy=(176, Y[175]),
            xytext=(215, Y.min() - 5), fontsize=9,
            arrowprops=dict(arrowstyle="->", lw=1.0))
ax.set_title("Годовые данные нейтронного монитора Апатиты (APTY), 2015 г., "
             "суточное разрешение")
ax.set_ylabel("RCORR, имп./мин")
style_day_axis(ax)
fig.tight_layout()
fig.savefig("fig1_yearly_series.png", dpi=200)
plt.close(fig)

# Рисунок 2: подгонки M1 при различных beta0 и options
show_runs = [0, 3, 4, 6]          # удачный запуск, T0=180, T0=60, MaxIter=4
colors = ["tab:red", "tab:green", "tab:purple", "tab:orange"]
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.plot(X, Y, color="0.65", lw=0.8, marker=".", ms=2, label="данные")
for k, c in zip(show_runs, colors):
    name, beta0, options, beta, r2, rmse, info = run_results[k]
    tag = "не сошлось" if not info["success"] else f"T = {beta[2]:.0f}, R² = {r2:.3f}"
    ax.plot(X, modelfun_m1(beta, X), color=c, lw=1.4,
            label=f"beta0: {RUNS[k][0]}; {tag}")
ax.set_title("Подгонка синусоидальной модели при различных beta0 и options")
ax.set_ylabel("RCORR, имп./мин")
ax.legend(loc="upper left", fontsize=9)
style_day_axis(ax)
fig.tight_layout()
fig.savefig("fig2_beta0_runs.png", dpi=200)
plt.close(fig)

# Рисунок 3: сравнение моделей M1, M2, M3
fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True)
for ax, (name, fun, beta, se, Y_hat, r2, rmse, info) in zip(axes, model_results):
    ax.plot(X, Y, color="0.65", lw=0.8, marker=".", ms=2, label="данные")
    ax.plot(X, Y_hat, color="tab:red", lw=1.5, label="модель")
    ax.set_title(f"{name}   R² = {r2:.3f}, RMSE = {rmse:.1f} имп./мин",
                 fontsize=10)
    ax.set_ylabel("RCORR, имп./мин")
    ax.legend(loc="lower right", fontsize=9)
axes[-1].set_xlabel("Время, дни 2015 г.")
axes[-1].set_xticks([d for d, _ in MONTH_TICKS])
axes[-1].set_xticklabels([lbl for _, lbl in MONTH_TICKS])
axes[-1].set_xlim(0, 366)
fig.tight_layout()
fig.savefig("fig3_models.png", dpi=200)
plt.close(fig)

# Рисунок 4: остатки лучшей модели
fig, axes = plt.subplots(2, 1, figsize=(10, 5.6))
axes[0].plot(X, best_r, color="tab:blue", lw=0.9, marker=".", ms=3)
axes[0].axhline(0, color="black", lw=0.8, ls="--")
axes[0].annotate("Forbush-понижение", xy=(176, best_r[175]), xytext=(215, best_r.min() * 0.85),
                 fontsize=9, arrowprops=dict(arrowstyle="->", lw=1.0))
axes[0].set_title(f"Остатки лучшей модели ({best_name.split(':')[0]})")
axes[0].set_ylabel("Остаток, имп./мин")
style_day_axis(axes[0])
axes[1].hist(best_r, bins=30, color="tab:blue", alpha=0.75, edgecolor="white")
axes[1].axvline(0, color="black", lw=0.8, ls="--")
axes[1].set_title("Распределение остатков")
axes[1].set_xlabel("Остаток, имп./мин")
axes[1].set_ylabel("Число дней")
fig.tight_layout()
fig.savefig("fig4_residuals.png", dpi=200)
plt.close(fig)

# Рисунок 5: стандартный МНК vs Robust (лучшая модель), фрагмент с Forbush-понижением
fig, axes = plt.subplots(2, 1, figsize=(10, 6.0))
axes[0].plot(X, Y, color="0.65", lw=0.8, marker=".", ms=2, label="данные")
axes[0].plot(X, best_hat, color="tab:red", lw=1.4, ls="--",
             label="стандартный МНК")
axes[0].plot(X, hat_rob, color="tab:green", lw=1.4,
             label="Robust (потери Коши)")
axes[0].set_title(f"{best_name.split(':')[0]}: стандартная и устойчивая "
                  "(Robust) подгонки, весь год")
axes[0].set_ylabel("RCORR, имп./мин")
axes[0].legend(loc="lower right", fontsize=9)
style_day_axis(axes[0])

zoom = (X >= 150) & (X <= 200)    # июньское Forbush-понижение
axes[1].plot(X[zoom], Y[zoom], color="0.4", lw=0.9, marker=".", ms=4,
             label="данные")
axes[1].plot(X[zoom], best_hat[zoom], color="tab:red", lw=1.5,
             ls="--", label="стандартный МНК")
axes[1].plot(X[zoom], hat_rob[zoom], color="tab:green", lw=1.5,
             label="Robust (потери Коши)")
axes[1].set_title("Фрагмент: Forbush-понижение 22.06.2015 (дни 150–200)")
axes[1].set_ylabel("RCORR, имп./мин")
axes[1].set_xlabel("Время, дни 2015 г.")
axes[1].legend(loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig("fig5_robust.png", dpi=200)
plt.close(fig)

print("\nГрафики сохранены: fig1_yearly_series.png, fig2_beta0_runs.png, "
      "fig3_models.png, fig4_residuals.png, fig5_robust.png")
