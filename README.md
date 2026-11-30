# Lab-6 problema #3 


# ============================================================
# TALLER DE METODOS NUMERICOS - PROBLEMA 3
# REGRESION LINEAL SIMPLE Y MULTIPLE
# Resuelve Seccion A (a-f) y Seccion B (a-g)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.formula.api import ols
from pathlib import Path

# 1. CARPETA DE RESULTADOS
carpeta = Path("resultados_problema3")
carpeta.mkdir(exist_ok=True)

# Guardaremos todas las respuestas en un archivo TXT
reporte = []

def mostrar(texto=""):
    texto = str(texto)
    print(texto)
    reporte.append(texto)

def pregunta(numero, texto):
    mostrar("\n" + "=" * 65)
    mostrar(f"PREGUNTA {numero}: {texto}")
    mostrar("=" * 65)

def guardar_tabla(tabla, nombre):
    tabla.to_csv(carpeta / nombre, index=True)

# 2. DATOS ORIGINALES DEL APENDICE
# y = rendimiento de gasolina (millas/galon)
# x1 = cilindrada del motor (pulgadas cubicas)
# x6 = numero de gargantas del carburador

datos = [
    ("Apollo", 18.90, 350, 4),
    ("Omega", 17.00, 350, 4),
    ("Nova", 20.00, 250, 1),
    ("Monarch", 18.25, 351, 2),
    ("Duster", 20.07, 225, 1),
    ("Jenson Conv.", 11.20, 440, 4),
    ("Skyhawk", 22.12, 231, 2),
    ("Monza", 21.47, 262, 2),
    ("Scirocco", 34.70, 89.7, 2),
    ("Corolla SR-5", 30.40, 96.9, 2),
    ("Camaro", 16.50, 350, 4),
    ("Datsun B210", 36.50, 85.3, 2),
    ("Capri II", 21.50, 171, 2),
    ("Pacer", 19.70, 258, 1),
    ("Babcat", 20.30, 140, 2),
    ("Granada", 17.80, 302, 2),
    ("Eldorado", 14.39, 500, 4),
    ("Imperial", 14.89, 440, 4),
    ("Nova LN", 17.80, 350, 4),
    ("Valiant", 16.41, 318, 2),
    ("Starfire", 23.54, 231, 2),
    ("Cordoba", 21.47, 360, 2),
    ("Trans AM", 16.59, 400, 4),
    ("Corolla E-5", 31.90, 96.9, 2),
    ("Astre", 29.40, 140, 2),
    ("Mark IV", 13.27, 460, 4),
    ("Celica GT", 23.90, 133.6, 2),
    ("Charger SE", 19.73, 318, 2),
    ("Cougar", 13.90, 351, 2),
    ("Elite", 13.27, 351, 2),
    ("Matador", 13.77, 360, 4),
    ("Corvette", 16.50, 350, 4)
]

df = pd.DataFrame(
    datos, columns=["automovil", "y", "x1", "x6"]
)

df.to_csv(carpeta / "datos_originales.csv", index=False)

mostrar("PROBLEMA 3 - REGRESION LINEAL")
mostrar(f"Total de automoviles: {len(df)}")
mostrar("Nivel de confianza: 95%")
mostrar("Nivel de significancia: 0.05")

# 3. AJUSTAR AMBOS MODELOS
simple = ols("y ~ x1", data=df).fit()
multiple = ols("y ~ x1 + x6", data=df).fit()

anova_simple = sm.stats.anova_lm(simple, typ=1)
anova_multiple = sm.stats.anova_lm(multiple, typ=1)

guardar_tabla(anova_simple, "anova_simple.csv")
guardar_tabla(anova_multiple, "anova_multiple.csv")

# Valores para las predicciones
x1_nuevo = 275
x6_nuevo = 2

nuevo_simple = pd.DataFrame({"x1": [x1_nuevo]})

nuevo_multiple = pd.DataFrame({
    "x1": [x1_nuevo],
    "x6": [x6_nuevo]
})

pred_simple = simple.get_prediction(
    nuevo_simple
).summary_frame(alpha=0.05)

pred_multiple = multiple.get_prediction(
    nuevo_multiple
).summary_frame(alpha=0.05)

pred_simple.to_csv(
    carpeta / "prediccion_simple.csv", index=False
)
pred_multiple.to_csv(
    carpeta / "prediccion_multiple.csv", index=False
)

# ============================================================
# SECCION A - REGRESION LINEAL SIMPLE
# ============================================================

mostrar("\n\n########## SECCION A ##########")

# A - a
pregunta(
    "A-a",
    "Ajustar una regresion lineal simple entre y y x1"
)

b0 = simple.params["Intercept"]
b1 = simple.params["x1"]

mostrar(f"Ecuacion: y = {b0:.6f} + ({b1:.6f})*x1")
mostrar(f"Intercepto: {b0:.6f}")
mostrar(f"Pendiente: {b1:.6f}")

if b1 < 0:
    mostrar(
        "Interpretacion: a mayor cilindrada, el modelo "
        "estima un menor rendimiento de gasolina."
    )
else:
    mostrar(
        "Interpretacion: a mayor cilindrada, el modelo "
        "estima un mayor rendimiento de gasolina."
    )

# A - b
pregunta(
    "A-b",
    "Tabla ANOVA y significancia de la regresion simple"
)

mostrar(anova_simple.to_string())
mostrar(f"\nEstadistico F: {simple.fvalue:.6f}")
mostrar(f"Valor p: {simple.f_pvalue:.6e}")

if simple.f_pvalue < 0.05:
    mostrar(
        "Conclusion: la regresion es estadisticamente "
        "significativa al 5%."
    )
else:
    mostrar(
        "Conclusion: no hay evidencia suficiente de "
        "significancia estadistica al 5%."
    )

# A - c
pregunta(
    "A-c",
    "Porcentaje de variabilidad explicada"
)

mostrar(f"R2 = {simple.rsquared:.6f}")
mostrar(
    f"Variabilidad explicada = "
    f"{simple.rsquared * 100:.2f}%"
)
mostrar(
    f"Variabilidad no explicada = "
    f"{(1 - simple.rsquared) * 100:.2f}%"
)

# A - d
pregunta(
    "A-d",
    "Intervalo de confianza del 95% para el rendimiento "
    "promedio con x1=275"
)

mostrar(f"Media estimada: {pred_simple['mean'].iloc[0]:.4f}")
mostrar(
    f"IC 95%: "
    f"[{pred_simple['mean_ci_lower'].iloc[0]:.4f}, "
    f"{pred_simple['mean_ci_upper'].iloc[0]:.4f}]"
)
mostrar("Unidades: millas por galon.")
mostrar(
    "Este intervalo estima el rendimiento promedio "
    "de automoviles con cilindrada de 275 pulg3."
)

# A - e
pregunta(
    "A-e",
    "Estimacion puntual e intervalo de prediccion del "
    "95% para un automovil con x1=275"
)

mostrar(
    f"Prediccion puntual: "
    f"{pred_simple['mean'].iloc[0]:.4f} millas/galon"
)
mostrar(
    f"IP 95%: "
    f"[{pred_simple['obs_ci_lower'].iloc[0]:.4f}, "
    f"{pred_simple['obs_ci_upper'].iloc[0]:.4f}]"
)

# A - f
pregunta(
    "A-f",
    "Comparar el intervalo de confianza y de prediccion"
)

ancho_ic = (
    pred_simple["mean_ci_upper"].iloc[0]
    - pred_simple["mean_ci_lower"].iloc[0]
)
ancho_ip = (
    pred_simple["obs_ci_upper"].iloc[0]
    - pred_simple["obs_ci_lower"].iloc[0]
)

mostrar(f"Amplitud del IC: {ancho_ic:.4f}")
mostrar(f"Amplitud del IP: {ancho_ip:.4f}")
mostrar(
    "El intervalo de prediccion es mas amplio porque "
    "considera tanto la incertidumbre de la media "
    "como la variacion individual de los automoviles."
)

# ============================================================
# SECCION B - REGRESION LINEAL MULTIPLE
# ============================================================

mostrar("\n\n########## SECCION B ##########")

# B - a
pregunta(
    "B-a",
    "Ajustar regresion multiple con x1 y x6"
)

m0 = multiple.params["Intercept"]
m1 = multiple.params["x1"]
m6 = multiple.params["x6"]

mostrar(
    f"Ecuacion: y = {m0:.6f} + ({m1:.6f})*x1 "
    f"+ ({m6:.6f})*x6"
)
mostrar(
    "Cada coeficiente representa el cambio estimado "
    "en rendimiento cuando su variable aumenta una "
    "unidad y la otra permanece constante."
)

# B - b
pregunta(
    "B-b",
    "Tabla ANOVA y significancia de regresion multiple"
)

mostrar(anova_multiple.to_string())
mostrar(f"\nF del modelo: {multiple.fvalue:.6f}")
mostrar(f"Valor p global: {multiple.f_pvalue:.6e}")

if multiple.f_pvalue < 0.05:
    mostrar("Conclusion: el modelo multiple es significativo.")
else:
    mostrar(
        "Conclusion: el modelo multiple no es "
        "significativo al 5%."
    )

# B - c
pregunta(
    "B-c",
    "Calcular y comparar R2 y R2 ajustado"
)

comparacion = pd.DataFrame({
    "Modelo": ["Simple", "Multiple"],
    "R2": [simple.rsquared, multiple.rsquared],
    "R2 ajustado": [
        simple.rsquared_adj,
        multiple.rsquared_adj
    ],
    "Error residual": [
        np.sqrt(simple.mse_resid),
        np.sqrt(multiple.mse_resid)
    ]
})

mostrar(comparacion.to_string(index=False))

comparacion.to_csv(
    carpeta / "comparacion_modelos.csv", index=False
)

if multiple.rsquared_adj > simple.rsquared_adj:
    mostrar(
        "El modelo multiple tiene mayor R2 ajustado."
    )
else:
    mostrar(
        "Agregar x6 no mejora el R2 ajustado."
    )

# B - d
pregunta(
    "B-d",
    "Intervalo de confianza del 95% para beta1"
)

intervalo_beta1 = multiple.conf_int(alpha=0.05).loc["x1"]

mostrar(f"Beta1 estimado: {m1:.6f}")
mostrar(
    f"IC 95%: [{intervalo_beta1.iloc[0]:.6f}, "
    f"{intervalo_beta1.iloc[1]:.6f}]"
)
mostrar(
    f"Valor p de beta1: {multiple.pvalues['x1']:.6e}"
)

if intervalo_beta1.iloc[0] * intervalo_beta1.iloc[1] > 0:
    mostrar(
        "El intervalo no contiene cero: beta1 es "
        "significativo al 5% dentro del modelo."
    )
else:
    mostrar(
        "El intervalo contiene cero: beta1 no "
        "es significativo al 5% dentro del modelo."
    )

# B - e
pregunta(
    "B-e",
    "Conclusiones de la regresion multiple"
)

mostrar(
    f"R2 simple: {simple.rsquared:.4f}"
)
mostrar(
    f"R2 multiple: {multiple.rsquared:.4f}"
)
mostrar(
    f"R2 ajustado simple: {simple.rsquared_adj:.4f}"
)
mostrar(
    f"R2 ajustado multiple: {multiple.rsquared_adj:.4f}"
)

mostrar(
    f"Valor p de x6: {multiple.pvalues['x6']:.6e}"
)

if multiple.pvalues["x6"] < 0.05:
    mostrar(
        "El numero de gargantas aporta evidencia "
        "estadistica adicional al controlar la cilindrada."
    )
else:
    mostrar(
        "No se encontro evidencia estadistica suficiente "
        "de un aporte adicional de x6 al controlar x1."
    )

if multiple.rsquared_adj > simple.rsquared_adj:
    mostrar(
        "El modelo multiple presenta un mejor ajuste "
        "segun el R2 ajustado."
    )
else:
    mostrar(
        "El modelo simple resulta preferible segun "
        "el criterio del R2 ajustado."
    )

mostrar(
    "Estas relaciones son estadisticas y no "
    "demuestran causalidad."
)

# B - f
pregunta(
    "B-f",
    "IC 95% para el rendimiento promedio con "
    "x1=275 y x6=2"
)

mostrar(
    f"Media estimada: "
    f"{pred_multiple['mean'].iloc[0]:.4f}"
)
mostrar(
    f"IC 95%: "
    f"[{pred_multiple['mean_ci_lower'].iloc[0]:.4f}, "
    f"{pred_multiple['mean_ci_upper'].iloc[0]:.4f}]"
)
mostrar("Unidades: millas por galon.")

# B - g
pregunta(
    "B-g",
    "Intervalo de prediccion del 95% para un nuevo "
    "automovil con x1=275 y x6=2"
)

mostrar(
    f"Prediccion puntual: "
    f"{pred_multiple['mean'].iloc[0]:.4f}"
)
mostrar(
    f"IP 95%: "
    f"[{pred_multiple['obs_ci_lower'].iloc[0]:.4f}, "
    f"{pred_multiple['obs_ci_upper'].iloc[0]:.4f}]"
)

mostrar(
    "El intervalo de prediccion es mas amplio "
    "porque incluye la variacion individual."
)

# ============================================================
# GRAFICAS PARA EL INFORME
# ============================================================

# GRAFICA 1: DISPERSION, RECTA E INTERVALOS
x = np.linspace(df.x1.min(), df.x1.max(), 250)

pred_grafica = simple.get_prediction(
    pd.DataFrame({"x1": x})
).summary_frame(alpha=0.05)

plt.figure(figsize=(10, 6))
plt.scatter(df.x1, df.y, label="32 automoviles")

plt.plot(
    x, pred_grafica["mean"],
    color="red", label="Regresion simple"
)

plt.fill_between(
    x,
    pred_grafica["mean_ci_lower"].to_numpy(),
    pred_grafica["mean_ci_upper"].to_numpy(),
    alpha=0.30,
    label="Confianza 95%"
)

plt.fill_between(
    x,
    pred_grafica["obs_ci_lower"].to_numpy(),
    pred_grafica["obs_ci_upper"].to_numpy(),
    alpha=0.12,
    label="Prediccion 95%"
)

plt.axvline(275, color="gray", linestyle="--")
plt.title("Regresion simple e intervalos")
plt.xlabel("Cilindrada (pulgadas cubicas)")
plt.ylabel("Rendimiento (millas/galon)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    carpeta / "01_regresion_simple.png", dpi=300
)
plt.show()

# GRAFICA 2: REGRESION MULTIPLE
plt.figure(figsize=(10, 6))

for gargantas in sorted(df.x6.unique()):
    grupo = df[df.x6 == gargantas]

    plt.scatter(
        grupo.x1, grupo.y,
        label=f"Datos x6={gargantas}"
    )

    pred = multiple.predict(
        pd.DataFrame({
            "x1": x,
            "x6": np.full(len(x), gargantas)
        })
    )

    plt.plot(
        x, pred,
        label=f"Modelo x6={gargantas}"
    )

plt.title("Regresion multiple por tipo de carburador")
plt.xlabel("Cilindrada (pulgadas cubicas)")
plt.ylabel("Rendimiento (millas/galon)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    carpeta / "02_regresion_multiple.png", dpi=300
)
plt.show()

# GRAFICA 3: COMPARACION REAL VS PREDICHO
plt.figure(figsize=(9, 6))

plt.scatter(
    df.y, simple.fittedvalues,
    label="Simple"
)
plt.scatter(
    df.y, multiple.fittedvalues,
    label="Multiple"
)

limites = [
    min(df.y.min(), simple.fittedvalues.min(),
        multiple.fittedvalues.min()),
    max(df.y.max(), simple.fittedvalues.max(),
        multiple.fittedvalues.max())
]

plt.plot(limites, limites, "k--", label="Ideal")
plt.title("Valores reales vs predichos")
plt.xlabel("Rendimiento real")
plt.ylabel("Rendimiento estimado")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    carpeta / "03_comparacion_modelos.png", dpi=300
)
plt.show()

# GRAFICA 4: ANALISIS DE RESIDUOS
fig, ejes = plt.subplots(1, 2, figsize=(12, 5))

ejes[0].scatter(
    simple.fittedvalues, simple.resid
)
ejes[0].axhline(0, color="red", linestyle="--")
ejes[0].set_title("Residuos: modelo simple")
ejes[0].set_xlabel("Valores estimados")
ejes[0].set_ylabel("Residuos")
ejes[0].grid(alpha=0.3)

ejes[1].scatter(
    multiple.fittedvalues, multiple.resid
)
ejes[1].axhline(0, color="red", linestyle="--")
ejes[1].set_title("Residuos: modelo multiple")
ejes[1].set_xlabel("Valores estimados")
ejes[1].set_ylabel("Residuos")
ejes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    carpeta / "04_residuos.png", dpi=300
)
plt.show()

# ============================================================
# EXPORTAR RESULTADOS FINALES
# ============================================================

with open(
    carpeta / "preguntas_y_respuestas.txt",
    "w",
    encoding="utf-8"
) as archivo:
    archivo.write("\n".join(reporte))

with open(
    carpeta / "resumen_estadistico.txt",
    "w",
    encoding="utf-8"
) as archivo:
    archivo.write("MODELO SIMPLE\n")
    archivo.write(simple.summary().as_text())
    archivo.write("\n\nMODELO MULTIPLE\n")
    archivo.write(multiple.summary().as_text())

print("\n" + "=" * 65)
print("PROBLEMA 3 COMPLETADO")
print("Secciones A y B resueltas.")
print("Resultados guardados en:", carpeta.resolve())
print("=" * 65)
