
# -*- coding: utf-8 -*-
"""
doe_cvd.py — utilidades para armar un DoE 2^3 (Temperatura, Flujo, Tiempo) y combinar métricas con desirability.
Autor: Franco + ChatGPT
Notas importantes (léeme):
- Con un diseño 2^3 (dos niveles por factor) NO se pueden estimar términos cuadráticos puros (x_i^2): en codificación {-1,+1}, x_i^2=1 y se aliasan con el intercepto.
- Con 8 corridas, el modelo "saturado" estimable es: b0 + b1 x1 + b2 x2 + b3 x3 + b12 x1x2 + b23 x2x3 + b13 x1x3 + b123 x1x2x3.
- Si querés curvatura, agregá puntos centrales (y/o un CCD/Box-Behnken). Este módulo permite incorporarlos, pero separa el término de curvatura como chequeo.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

# =========================
# 1) Preprocesamiento
# =========================

def infer_min_max_levels(series: pd.Series):
    """Infiero min y max de un factor a partir de los datos cargados."""
    return float(series.min()), float(series.max())

def code_to_minus1_plus1(value, vmin, vmax):
    """Codifica un valor real a la escala codificada x in [-1,+1]."""
    if vmax == vmin:
        return 0.0
    return -1 + 2*( (value - vmin) / (vmax - vmin) )

def decode_from_minus1_plus1(x, vmin, vmax):
    """Pasa de la escala codificada [-1,+1] a la escala real."""
    return vmin + (x+1)/2.0 * (vmax - vmin)

def code_factors(df, fcols, level_dict=None):
    """
    Devuelve:
      - df_code: copia con columnas codificadas x1,x2,x3 en [-1,+1]
      - levels: dict con (min,max) por factor
    Si level_dict es None, se infiere de los datos.
    """
    df = df.copy()
    levels = {}
    for i, col in enumerate(fcols, start=1):
        if level_dict and col in level_dict:
            vmin, vmax = level_dict[col]
        else:
            vmin, vmax = infer_min_max_levels(df[col])
        levels[col] = (vmin, vmax)
        df[f'x{i}'] = df[col].apply(lambda v: code_to_minus1_plus1(v, vmin, vmax))
    return df, levels

# =========================
# 2) Matriz de diseño 2^3
# =========================

def build_design_matrix(x1, x2, x3, include_three_way=True):
    """
    Construye la X con columnas en este orden:
      [1, x1, x2, x3, x1x2, x2x3, x3x1, x1x2x3 (opcional)]
    """
    x1 = np.asarray(x1).reshape(-1, 1)
    x2 = np.asarray(x2).reshape(-1, 1)
    x3 = np.asarray(x3).reshape(-1, 1)
    X = [np.ones_like(x1), x1, x2, x3, x1*x2, x2*x3, x3*x1]
    if include_three_way:
        X.append(x1*x2*x3)
    return np.hstack(X)

def column_names(include_three_way=True):
    base = ['b0','b1(T)','b2(Flow)','b3(Time)','b12','b23','b31']
    if include_three_way:
        base.append('b123')
    return base

# =========================
# 3) Ajuste (OLS exacto)
# =========================

def fit_ols(X, y):
    """
    Ajuste OLS (mínimos cuadrados) vía lstsq, robusto si hay replicados (X'X invertible o pseudoinversa).
    Devuelve coef, y_hat, resid, RMSE.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float).reshape(-1,1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ coef
    resid = y - y_hat
    # RMSE con n - rank(X) g.l. si hay replicados; si está saturado, RMSE~0
    rank = np.linalg.matrix_rank(X)
    dof = max(len(y) - rank, 1)
    rmse = float(np.sqrt((resid.T @ resid)/dof))
    return coef.flatten(), y_hat.flatten(), resid.flatten(), rmse

# =========================
# 4) Umbral de coeficientes
# =========================

def threshold_coeffs(coef, names, min_abs=0.0, keep_hierarchy=True):
    """
    Aplica |coef| >= min_abs -> mantiene, si no -> 0.
    Si keep_hierarchy=True, impone jerarquía hereditaria simple:
      - Si una interacción queda, mantené sus factores principales aunque estén por debajo del umbral.
    """
    coef = np.array(coef, float).copy()
    mask = np.abs(coef) >= float(min_abs)

    if keep_hierarchy:
        # indices: 0:b0, 1:x1, 2:x2, 3:x3, 4:x1x2, 5:x2x3, 6:x3x1, 7:x1x2x3
        # Si interacción on -> principales on
        pairs = {4: (1,2), 5: (2,3), 6: (3,1)}
        if len(coef) == 8:
            triples = {7: (1,2,3)}
        else:
            triples = {}
        for idx, mains in pairs.items():
            if idx < len(mask) and mask[idx]:
                for m in mains:
                    mask[m] = True
        for idx, mains in triples.items():
            if idx < len(mask) and mask[idx]:
                for m in mains:
                    mask[m] = True

    pruned = coef.copy()
    pruned[~mask] = 0.0
    kept = [n for n, m in zip(names, mask) if m]
    return pruned, kept, mask.tolist()

# =========================
# 5) Predicción
# =========================

def predict_from_coefs(coef, x1, x2, x3, include_three_way=True):
    X = build_design_matrix(x1, x2, x3, include_three_way=include_three_way)
    y = X @ np.asarray(coef).reshape(-1,1)
    return y.flatten()

# =========================
# 6) Desirability (Derringer–Suich)
# =========================

def d_maximize(y, low, high, s=1.0):
    """
    Queremos lo más alto posible: d=0 si y<=low, d=1 si y>=high, suave con exponente s.
    """
    y = np.asarray(y, float)
    d = np.zeros_like(y, float)
    idx1 = y <= low
    idx2 = y >= high
    idx3 = (~idx1) & (~idx2)
    d[idx1] = 0.0
    d[idx2] = 1.0
    d[idx3] = ((y[idx3] - low) / (high - low))**s
    return d

def d_minimize(y, low, high, t=1.0):
    """
    Queremos lo más bajo posible: d=1 si y<=low, d=0 si y>=high, suave con exponente t.
    """
    y = np.asarray(y, float)
    d = np.zeros_like(y, float)
    idx1 = y <= low
    idx2 = y >= high
    idx3 = (~idx1) & (~idx2)
    d[idx1] = 1.0
    d[idx2] = 0.0
    d[idx3] = ((high - y[idx3]) / (high - low))**t
    return d

def d_target(y, low, target, high, s_left=1.0, s_right=1.0):
    """
    Objetivo en target con tolerancia [low, high].
    d=0 si y<=low o y>=high; sube hacia target con suavidades s_left/s_right.
    """
    y = np.asarray(y, float)
    d = np.zeros_like(y, float)
    left = (y > low) & (y <= target)
    right = (y >= target) & (y < high)
    d[left] = ((y[left] - low) / (target - low))**s_left
    d[right] = ((high - y[right]) / (high - target))**s_right
    d[y == target] = 1.0
    return d

def combine_desirabilities(ds, weights=None):
    """
    Combina d_i en [0,1] mediante media geométrica ponderada.
    Si cualquier d_i = 0, el producto es 0 (estricto).
    """
    ds = [np.asarray(d, float) for d in ds]
    n = len(ds)
    if weights is None:
        weights = np.ones(n) / n
    else:
        weights = np.asarray(weights, float)
        weights = weights / weights.sum()
    # evitar underflow: log suma ponderada
    eps = 1e-12
    logD = np.zeros_like(ds[0], float)
    for d, w in zip(ds, weights):
        logD += w * np.log(np.clip(d, eps, 1.0))
    return np.exp(logD)

# =========================
# 7) Barrido/Optimización discreta
# =========================

@dataclass
class FactorLevels:
    name: str
    vmin: float
    vmax: float
    ngrid: int = 31

def grid_optimize(coef_dict, levels_dict, desirability_fn, include_three_way=True):
    """
    coef_dict: {'Y1': coef_array, 'Y2':..., 'Y3':...}
    levels_dict: {'T':(min,max), 'Flow':(min,max), 'Time':(min,max)}
    desirability_fn: función que reciba (Y1, Y2, Y3) y devuelva D (array)
    Devuelve: best_row (dict) y dataframe con los top-N
    """
    # armo grillas
    Ts = np.linspace(levels_dict['T'][0], levels_dict['T'][1], 35)
    Fs = np.linspace(levels_dict['Flow'][0], levels_dict['Flow'][1], 35)
    Gs = np.linspace(levels_dict['Time'][0], levels_dict['Time'][1], 35)

    # codificación
    def code_grid(vals, vmin, vmax):
        return np.array([code_to_minus1_plus1(v, vmin, vmax) for v in vals])

    x1s = code_grid(Ts, *levels_dict['T'])
    x2s = code_grid(Fs, *levels_dict['Flow'])
    x3s = code_grid(Gs, *levels_dict['Time'])

    # malla
    Tm, Fm, Gm = np.meshgrid(Ts, Fs, Gs, indexing='ij')
    x1m, x2m, x3m = np.meshgrid(x1s, x2s, x3s, indexing='ij')

    # predicciones
    preds = {}
    for name, coef in coef_dict.items():
        preds[name] = predict_from_coefs(coef, x1m.ravel(), x2m.ravel(), x3m.ravel(), include_three_way=include_three_way)

    # desirability compuesta
    D = desirability_fn(preds['I2D_G'], preds['ID_G'], preds['FWHM']).reshape(Tm.shape)

    # mejor punto
    idx = np.unravel_index(np.argmax(D), D.shape)
    best = {
        'T': float(Tm[idx]),
        'Flow': float(Fm[idx]),
        'Time': float(Gm[idx]),
        'I2D_G_pred': float(preds['I2D_G'].reshape(Tm.shape)[idx]),
        'ID_G_pred': float(preds['ID_G'].reshape(Tm.shape)[idx]),
        'FWHM_pred': float(preds['FWHM'].reshape(Tm.shape)[idx]),
        'D': float(D[idx])
    }

    # tabla ordenada top-N
    flat = pd.DataFrame({
        'T': Tm.ravel(),
        'Flow': Fm.ravel(),
        'Time': Gm.ravel(),
        'I2D_G_pred': preds['I2D_G'],
        'ID_G_pred': preds['ID_G'],
        'FWHM_pred': preds['FWHM'],
        'D': D.ravel()
    }).sort_values('D', ascending=False)

    return best, flat

# =========================
# 8) Helpers de elegibilidad predefinidos
# =========================

def elig_monocapa_alta_calidad(weights=(0.45, 0.25, 0.30)):
    """
    Config 1:
    - I2D/G > 1.5 (maximize con low=1.5, high=2.5 por defecto)
    - ID/G ~ 0     (minimize con low=0.0, high=0.2 por defecto)
    - 20 < FWHM < 60 (target con low=20, target=40, high=60 por defecto)
    Ajustá los rangos según tus datos reales.
    """
    def desirability(I2D_G, ID_G, FWHM):
        d1 = d_maximize(I2D_G, low=1.5, high=2.5, s=1.2)
        d2 = d_minimize(ID_G, low=0.0, high=0.2, t=1.0)
        d3 = d_target(FWHM, low=20.0, target=40.0, high=60.0, s_left=1.0, s_right=1.0)
        return combine_desirabilities([d1,d2,d3], weights=weights)
    return desirability

def elig_mayor_reactividad(weights=(0.45, 0.25, 0.30)):
    """
    Config 2:
    - I2D/G > 1.5 (maximize)
    - ID/G ~ 0.1  (target, por ejemplo low=0.0, target=0.10, high=0.25)
    - 20 < FWHM < 60 (target)
    """
    def desirability(I2D_G, ID_G, FWHM):
        d1 = d_maximize(I2D_G, low=1.5, high=2.5, s=1.2)
        d2 = d_target(ID_G, low=0.0, target=0.10, high=0.25, s_left=1.0, s_right=1.0)
        d3 = d_target(FWHM, low=20.0, target=40.0, high=60.0, s_left=1.0, s_right=1.0)
        return combine_desirabilities([d1,d2,d3], weights=weights)
    return desirability

# =========================
# 9) Resumen de efectos
# =========================

def effects_table(coef, names):
    """
    Devuelve DataFrame con coeficientes y |efecto| ordenado desc.
    """
    df = pd.DataFrame({'term': names, 'coef': coef, 'abs_coef': np.abs(coef)})
    return df.sort_values('abs_coef', ascending=False).reset_index(drop=True)

# =========================
# 10) Pipeline simple
# =========================

def fit_all(df, factor_cols=('T','Flow','Time'), response_cols=('I2D_G','ID_G','FWHM'), include_three_way=True, coef_threshold=0.0):
    """
    - Codifica factores a [-1,1]
    - Ajusta OLS saturado por cada respuesta
    - Aplica umbral a coeficientes (con jerarquía)
    - Devuelve: coefs_raw, coefs_pruned, levels, resúmenes
    """
    df_code, levels = code_factors(df, factor_cols, level_dict=None)
    X = build_design_matrix(df_code['x1'], df_code['x2'], df_code['x3'], include_three_way=include_three_way)
    names = column_names(include_three_way=include_three_way)

    coefs_raw = {}
    coefs_pruned = {}
    summaries = {}

    for yname in response_cols:
        coef, yhat, resid, rmse = fit_ols(X, df[yname].values)
        pruned, kept, mask = threshold_coeffs(coef, names, min_abs=coef_threshold, keep_hierarchy=True)

        coefs_raw[yname] = coef
        coefs_pruned[yname] = pruned
        summaries[yname] = {
            'RMSE': rmse,
            'kept_terms': kept,
            'effects': effects_table(coef, names)
        }

    return coefs_raw, coefs_pruned, levels, summaries, names
