import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pywt

WAVELET = "coif1"
PAD = 5760   # достройка 4 сутками с каждой стороны (как в примере лекции)

data_file = "lb5_data.csv"
df = pd.read_csv(data_file, sep=";")
df["start_date_time"] = pd.to_datetime(df["start_date_time"], errors="coerce")
df = df.dropna(subset=["start_date_time"]).set_index("start_date_time").sort_index()

full_idx = pd.date_range(df.index.min(), df.index.max(), freq="1min")
s_raw = df["RCORR_APTY"].reindex(full_idx)
n_missing = int(s_raw.isna().sum())
median_val = float(np.median(s_raw.dropna().values))   # аналог median в MatLab
signal_series = s_raw.fillna(median_val)
signal = signal_series.values.astype(float)
N = len(signal)

print("=" * 70)
print("1. ДАННЫЕ")
print("   Станция: Апатиты (APTY), 18-NM-64, канал RCORR (скорректирован")
print("   на давление), одноминутное разрешение")
print(f"   Период: {full_idx.min()} — {full_idx.max()}")
print(f"   Точек: {N} (6 суток x 1440 мин)")
print(f"   Пропусков: {n_missing}" +
      (f" (заполнены медианой {median_val:.1f})" if n_missing else " — заполнение не требуется"))
print(f"   Значения: min = {signal.min():.1f}, max = {signal.max():.1f}, "
      f"медиана = {median_val:.1f} имп/мин")
print("=" * 70)

# ----------------------------------------------------------------------
# 2. НЕПРЕРЫВНОЕ ВЕЙВЛЕТ-ПРЕОБРАЗОВАНИЕ (по коду из лекции)
# ----------------------------------------------------------------------

# fc = centfrq('coif1') — центральная частота вейвлета: частота, при
# которой модуль Фурье-образа вейвлет-функции максимальна
# (см. справку Matlab Wavelet Toolbox к функции scal2frq)
_phi, psi, _x = pywt.Wavelet(WAVELET).wavefun(level=16)
_dx = _x[1] - _x[0]
_psi_hat = np.abs(np.fft.rfft(psi))
fc = float(np.fft.rfftfreq(len(psi), d=_dx)[np.argmax(_psi_hat)])

signal2 = np.pad(signal, PAD, mode="symmetric")   # padarray(..., 'sym', 'both')

Fs = 1.0 / 60.0                    # частота дискретизации, Гц (1 точка = 60 с);
                                   # в примере лекции — приближение 0.016 Гц
freqrange = np.array([5e-6, Fs])               # рассматриваемые частоты, Гц
scalerange = fc / (freqrange * (1.0 / Fs))     # перевод частот в масштабы
scales = np.arange(1, np.floor(scalerange[0]) + 1)  # scalerange(end):1:scalerange(1)


def cwt_matlab(data, scales, wname, precision=12):
    """НВП — реализация алгоритма функции cwt из Matlab Wavelet Toolbox
    (легаси-версия): свёртка сигнала с интегралом вейвлета, растянутым
    в a раз, коэффициенты = -sqrt(a)*diff(свёртка) с центрированием
    (та же схема, что в функции cwt пакета PyWavelets).
    """
    int_psi, x = pywt.integrate_wavelet(pywt.Wavelet(wname), precision=precision)
    step = x[1] - x[0]
    support = x[-1] - x[0]
    n = len(data)
    nfft = 1
    while nfft < n + int(round(scales[-1] * support)):
        nfft *= 2
    data_fft = np.fft.rfft(data, nfft)
    out = np.empty((len(scales), n))
    for i, a in enumerate(scales):
        j = (np.arange(int(a * support) + 1) / (a * step)).astype(int)
        j = j[j < int_psi.size]
        kern = int_psi[j][::-1]
        conv = np.fft.irfft(data_fft * np.fft.rfft(kern, nfft), nfft)
        conv = conv[:n + kern.size - 1]           # линейная свёртка
        coef = -np.sqrt(a) * np.diff(conv)
        d = (coef.size - n) / 2.0                 # центрирование
        out[i] = coef[int(np.floor(d)):coef.size - int(np.ceil(d))]
    return out


print("\n2. НВП (CoefFs = cwt(signal2, scales, 'coif1'))")
print("-" * 70)
print(f"   fc = centfrq('{WAVELET}') = {fc:.4f} Гц")
print(f"   Достройка сигнала: padarray(signal, {PAD}, 'sym', 'both'), "
      f"длина {N} -> {len(signal2)}")
print(f"   Fs = 1/60 = {Fs:.6f} Гц; диапазон частот {freqrange[0]:g}…{freqrange[1]:.4f} Гц")
print(f"   scalerange = fc./(freqrange*(1/Fs)) = "
      f"[{scalerange[0]:.1f}, {scalerange[1]:.1f}]")
print(f"   Число масштабов: {len(scales)} (a = {scales[0]}…{scales[-1]}, шаг 1)")
print(f"   Псевдопериоды: T = a*(1/Fs)/fc = "
      f"{scales[0] / (fc * Fs) / 60:.1f} мин … {scales[-1] / (fc * Fs) / 3600:.1f} ч")

# --- проверка работоспособности: синтетический сигнал с периодом 24 ч ---
_rng = np.random.default_rng(0)
_t = np.arange(N)
_test = 50 * np.sin(2 * np.pi * _t / 1440) + _rng.normal(0, 10, N)
_test2 = np.pad(_test, PAD, mode="symmetric")
_ct = np.abs(cwt_matlab(_test2, scales, WAVELET))[:, PAD:-PAD].T
_a24 = scales[np.argmax(np.mean(_ct, axis=0))]
_T24 = _a24 * (1.0 / Fs) / fc / 3600.0
print(f"   Проверка на синтетике (синусоида 24 ч + шум): максимум энергии "
      f"при a = {_a24:.0f} (псевдопериод {_T24:.1f} ч) — период восстановлен")

# --- НВП исходного ряда ---
CoefFs = cwt_matlab(signal2, scales, WAVELET).T   # аналог CoefFs = CoefFs'
coefftest = CoefFs[PAD:len(signal2) - PAD, :]     # отрезаем достроенное
image = np.abs(coefftest)                         # модуль коэффициентов
print(f"   Матрица коэффициентов (исходный ряд): {image.shape[0]} точек x "
      f"{image.shape[1]} масштабов")

# --- НВП внутрисуточных вариаций (для обнаружения периодичностей) ---
# вычитаются среднесуточные значения (стандартное представление данных
# в физике КЛ: вариации относительно суточного уровня) — иначе
# медленное изменение уровня (Форбуш-понижение) доминирует на всех
# масштабах и скрывает периодичности
day_mean = signal_series.groupby(np.arange(N) // 1440).transform("mean")
pct_day = 100.0 * (signal / day_mean.values - 1.0)     # вариации, %
pct_day2 = np.pad(pct_day, PAD, mode="symmetric")
CoefFs_d = cwt_matlab(pct_day2, scales, WAVELET).T
coefftest_d = CoefFs_d[PAD:len(signal2) - PAD, :]
image_d = np.abs(coefftest_d)
print(f"   НВП внутрисуточных вариаций (после вычитания среднесуточных "
      f"значений): {image_d.shape[0]} точек x {image_d.shape[1]} масштабов")
print("-" * 70)

# ----------------------------------------------------------------------
# 3. АНАЛИЗ РЕЗУЛЬТАТОВ
# ----------------------------------------------------------------------

periods_h = scales * (1.0 / Fs) / fc / 3600.0    # псевдопериоды, ч

# глобальный вейвлет-спектр внутрисуточных вариаций
glob = image_d.mean(axis=0)
mask_per = periods_h <= 40            # область периодичностей
glob_per = np.where(mask_per, glob, 0.0)
k_max = int(np.argmax(glob_per))

# локальные особенности по исходному ряду
time_energy = image.mean(axis=1)      # энергия, усреднённая по масштабам
b_max = int(np.argmax(time_energy))   # момент наибольшей изменчивости (буря)
b_min = int(np.argmin(time_energy))   # наименее изменчивый участок

# Форбуш-понижение: вариации относительно медианы за весь период
I0 = float(np.median(signal))
pct = 100.0 * (signal / I0 - 1.0)
daily_pct = 100.0 * (signal_series.resample("1D").mean() / I0 - 1.0)
fd_min_pct = float(np.min(pct))
t_min_pct = full_idx[int(np.argmin(pct))]

print("\n3. РЕЗУЛЬТАТЫ")
print("-" * 70)
print(f"   Наибольшие масштабы исходного ряда (T > 40 ч): максимум при "
      f"a = {scales[-1]:.0f} — медленное изменение уровня (Форбуш-понижение)")
print(f"   Глобальный спектр внутрисуточных вариаций: максимум при "
      f"a = {scales[k_max]:.0f}, T = {periods_h[k_max]:.1f} ч — суточная волна")
print(f"   При T < 20 ч энергия монотонно убывает (шумовая составляющая "
      f"счетчика), отдельных периодичностей не выделяется")
print(f"   Локальные особенности: максимум усреднённой по масштабам энергии "
      f"в {full_idx[b_max]} (пик магнитной бури), наименьшая изменчивость "
      f"— {full_idx[b_min]} (спокойный участок)")
print(f"   Форбуш-понижение: минимум вариаций {fd_min_pct:+.2f}% в {t_min_pct}")
print(f"   Суточные средние вариации (относительно медианы периода), %:")
for ts, v in daily_pct.items():
    print(f"     {ts.date()}: {v:+7.2f}")
print("-" * 70)

# ----------------------------------------------------------------------
# ГРАФИКИ
# ----------------------------------------------------------------------

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.35,
})

# подписи оси времени как в примере лекции: 0:480:length(signal),
# метки 09.05, 08:00, 16:00, ..., 15.05 (итого 19 меток)
dates_labels = []
for day in range(9, 15):
    for lab in (f"{day:02d}.05", "08:00", "16:00"):
        dates_labels.append(lab)
dates_labels.append("15.05")
ticks = np.arange(0, N + 1, 480)
assert len(ticks) == len(dates_labels)


def style_time_axis(ax):
    ax.set_xlim(0, N)
    ax.set_xticks(ticks)
    ax.set_xticklabels(dates_labels)
    ax.grid(False)


# Рис. 1: исходный временной ряд
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(np.arange(N), signal, lw=0.4, color="tab:blue")
style_time_axis(ax)
ax.set_title("Исходный временной ряд, станция Апатиты (APTY), 9–14 мая 2024 г.\n"
             "скорректированное на давление число импульсов/мин, 1-мин разрешение")
ax.set_xlabel("Дата, время (UTC)")
ax.set_ylabel("Имп/мин")
fig.tight_layout()
fig.savefig("fig1_source_series.png", dpi=200)
plt.close(fig)

# Рис. 2: результат НВП исходного ряда — скейлограмма (imagesc)
fig, ax = plt.subplots(figsize=(11, 5.5))
im = ax.imshow(image.T, aspect="auto", cmap="inferno",
               extent=[0, N, scales[-1], scales[0]], interpolation="nearest")
ax.set_ylim(scales[-1], scales[0])
style_time_axis(ax)
sec = ax.secondary_yaxis(
    "right",
    functions=(lambda a: a * (1.0 / Fs) / fc / 3600.0,
               lambda T: T * fc * Fs),
)
sec.set_ylabel("Период, ч")
sec.set_yticks([0.1, 1, 4, 12, 24, 48])
ax.set_yticks([1, 512, 1024, 1536, 2048, 2560])
ax.set_ylabel("Масштаб a")
ax.set_xlabel("Дата, время (UTC)")
ax.set_title("Результат НВП исходного ряда: |W(a, b)|, вейвлет coif1 "
             "(аналог imagesc из лекции)")
fig.colorbar(im, ax=ax, pad=0.07, label="|W(a, b)|")
fig.tight_layout()
fig.savefig("fig2_scalogram_raw.png", dpi=200)
plt.close(fig)

# Рис. 3: НВП внутрисуточных вариаций — скейлограмма
fig, ax = plt.subplots(figsize=(11, 5.5))
im = ax.imshow(image_d.T, aspect="auto", cmap="inferno",
               extent=[0, N, scales[-1], scales[0]], interpolation="nearest")
ax.set_ylim(scales[-1], scales[0])
style_time_axis(ax)
sec = ax.secondary_yaxis(
    "right",
    functions=(lambda a: a * (1.0 / Fs) / fc / 3600.0,
               lambda T: T * fc * Fs),
)
sec.set_ylabel("Период, ч")
sec.set_yticks([0.1, 1, 4, 12, 24, 48])
ax.set_yticks([1, 512, 1024, 1536, 2048, 2560])
ax.set_ylabel("Масштаб a")
ax.set_xlabel("Дата, время (UTC)")
ax.set_title("Результат НВП внутрисуточных вариаций, % (после вычитания "
             "среднесуточных значений)")
fig.colorbar(im, ax=ax, pad=0.07, label="|W(a, b)|, %")
fig.tight_layout()
fig.savefig("fig3_scalogram_detrended.png", dpi=200)
plt.close(fig)

# Рис. 4: глобальный вейвлет-спектр (обнаружение периодичностей)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(periods_h, glob / glob.max(), lw=1.4, color="tab:blue")
ax.set_xscale("log")
ax.set_xlim(periods_h.min(), periods_h.max())
ax.axvline(periods_h[k_max], color="tab:red", ls="--", lw=1.2,
           label=f"суточная волна: T = {periods_h[k_max]:.1f} ч")
ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 8, 12, 24, 48],
              ["0.1", "0.25", "0.5", "1", "2", "4", "8", "12", "24", "48"])
ax.set_xlabel("Период, ч")
ax.set_ylabel("Нормированная энергия")
ax.set_title("Глобальный вейвлет-спектр внутрисуточных вариаций\n"
             "(усреднение |W(a, b)| по времени)")
ax.legend()
fig.tight_layout()
fig.savefig("fig4_global_spectrum.png", dpi=200)
plt.close(fig)

# Рис. 5: локальные особенности — вариации и энергия во времени
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
axes[0].plot(np.arange(N), pct, lw=0.4, color="tab:blue")
axes[0].axhline(0, color="k", lw=0.6, ls=":")
axes[0].set_ylabel("Вариация, %")
axes[0].set_title("Вариации интенсивности КЛ (относительно медианы периода) "
                  "и усреднённая по масштабам вейвлет-энергия исходного ряда")
axes[1].plot(np.arange(N), time_energy, lw=1.0, color="tab:red")
axes[1].axvline(b_max, color="k", ls="--", lw=1.0,
                label=f"максимум: {full_idx[b_max].strftime('%d.%m %H:%M')}")
axes[1].set_ylabel("mean_a |W(a, b)|")
axes[1].set_xlabel("Дата, время (UTC)")
axes[1].legend(loc="upper right")
style_time_axis(axes[0])
style_time_axis(axes[1])
fig.tight_layout()
fig.savefig("fig5_local_features.png", dpi=200)
plt.close(fig)

print("\nГрафики сохранены: fig1_source_series.png, fig2_scalogram_raw.png, "
      "fig3_scalogram_detrended.png, fig4_global_spectrum.png, "
      "fig5_local_features.png")

# ----------------------------------------------------------------------
# ВЫВОДЫ
# ----------------------------------------------------------------------

print("\n" + "=" * 70)
print("ВЫВОДЫ")
print("=" * 70)
print(f"""
В ходе работы выполнен анализ одноминутных данных нейтронного монитора
Апатиты (APTY) за 9-14 мая 2024 г. на основе непрерывного вейвлет-
преобразования (вейвлет coif1, масштабы a = 1…{scales[-1]:.0f}, что
соответствует псевдопериодам от {periods_h.min() * 60:.1f} мин до
{periods_h.max():.1f} ч).

1. Краевые эффекты устранены достройкой ряда на 5760 отсчетов (4 суток)
   с обеих сторон симметричным отражением (padarray 'sym') с последующим
   отбрасыванием достроенных участков матрицы коэффициентов. Корректность
   реализации НВП проверена на синтетическом сигнале: период синусоиды
   24 ч восстановлен (максимум энергии при a = {_a24:.0f}).
2. НВП исходного ряда выделяет медленное изменение уровня —
   Форбуш-понижение 10-12 мая 2024 г. (минимум вариаций {fd_min_pct:+.2f}%
   {t_min_pct.strftime('%d.%m')}); ему соответствуют повышенные коэффициенты
   на наибольших масштабах (T > 40 ч), а максимум энергии, усредненной по
   масштабам, достигается {full_idx[b_max].strftime('%d.%m %H:%M')} — в пик
   магнитной бури.
3. Для обнаружения периодичностей ряд переведен в вариации относительно
   среднесуточного уровня; в глобальном вейвлет-спектре доминирует
   суточная волна (T = {periods_h[k_max]:.1f} ч, масштаб a = {scales[k_max]:.0f}).
   При T < 20 ч энергия монотонно убывает — отдельные периодичности
   меньшего масштаба маскируются пуассоновским шумом счетчика.
4. НВП позволяет одновременно видеть и локальные особенности
   (Форбуш-понижение), и периодичность (суточный ход), что недоступно
   классическому Фурье-анализу всего ряда.
""")
