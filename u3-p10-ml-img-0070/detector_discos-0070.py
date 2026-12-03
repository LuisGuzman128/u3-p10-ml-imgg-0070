# ===========================================================================
# UIII Act 10: Aprendizaje Semisupervisado (Self-Training)
# Ejercicio No 26: Prediccion de fallo en discos duros (SMART)
# Alumno: Axel Guzman | NC: 0070 | Numero de Lista: 26
# ===========================================================================
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Paso 1: Creacion del Dataset SMART (Ejercicio No. 26 - 12 discos duros)
os.makedirs('datos-0070', exist_ok=True)
os.makedirs('resultados-0070', exist_ok=True)

datos_discos_duros = {
    'Disco_ID': [f'HDD-{i:03d}' for i in range(1, 13)],
    'Sectores_Reasignados': [0, 1, 180, 220, 0, 0, 2, 1, 195, 240, 170, 210],
    'Temperatura_C': [34, 36, 56, 60, 33, 35, 37, 34, 58, 62, 55, 59],
    'Etiqueta': [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]  # 0=Saludable, 1=Fallo Inminente, -1=Sin etiquetar
}

# Etiquetas reales de referencia para validar la precision al final
etiquetas_reales = np.array([0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])

df = pd.DataFrame(datos_discos_duros)
ruta_csv = os.path.join('datos-0070', 'discos_duros-0070.csv')
df.to_csv(ruta_csv, index=False)

print('=== 1. DATASET INICIAL DE DISCOS DUROS SMART (EJERCICIO #26) ===')
print(df)
print('\nResumen de etiquetas iniciales:')
print(df['Etiqueta'].value_counts().rename({-1: 'Sin Etiquetar (-1)', 0: 'Saludable (0)', 1: 'Fallo Inminente (1)'}))

# Paso 2: Escalado de Caracteristicas (Media = 0, Desviacion Estandar = 1)
X = df[['Sectores_Reasignados', 'Temperatura_C']]
y_semi = df['Etiqueta']
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Paso 3: Entrenamiento Semisupervisado con SelfTrainingClassifier
print('\n=== 2. AUTO-ENTRENAMIENTO SEMISUPERVISADO (THRESHOLD = 0.85) ===')
modelo_base = RandomForestClassifier(n_estimators=100, random_state=26)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)
modelo_semisupervisado.fit(X_escalado, y_semi)

df['Prediccion_Final'] = modelo_semisupervisado.predict(X_escalado)
df['Diagnostico_SMART'] = df['Prediccion_Final'].map({0: 'Saludable', 1: 'FALLO INMINENTE'})

print('\n=== 3. DIAGNOSTICO FINAL TRAS PROPAGAR ETIQUETAS ===')
print(df[['Disco_ID', 'Sectores_Reasignados', 'Temperatura_C', 'Etiqueta', 'Prediccion_Final', 'Diagnostico_SMART']])

# Paso 4: Evaluacion de Precision Real y Comparacion de Umbrales
precision = accuracy_score(etiquetas_reales, df['Prediccion_Final']) * 100
print(f'\n=== 4. PRECISION ALCANZADA CON SOLO 4 REGISTROS ETIQUETADOS ===')
print(f'Accuracy Score: {precision:.2f}%')

print('\nComparacion de umbrales de confianza:')
for umb in [0.95, 0.85, 0.60]:
    clf_umb = SelfTrainingClassifier(estimator=RandomForestClassifier(n_estimators=100, random_state=26), threshold=umb, verbose=False)
    clf_umb.fit(X_escalado, y_semi)
    acc_umb = accuracy_score(etiquetas_reales, clf_umb.predict(X_escalado)) * 100
    print(f'Threshold = {umb:.2f} -> Iteraciones: {clf_umb.n_iter_} | Precision: {acc_umb:.2f}%')

# Paso 5: Evaluador de Nuevo Disco Duro SMART en Tiempo Real
print('\n=== 5. EVALUADOR DE DISCO DURO SMART EN TIEMPO REAL ===')
try:
    sectores_nuevo = float(input('Ingresa los sectores reasignados del disco: '))
    temp_nueva = float(input('Ingresa la temperatura actual (C): '))
except (EOFError, ValueError):
    sectores_nuevo, temp_nueva = 190.0, 57.0
    print(f'Evaluando disco de prueba -> Sectores Reasignados: {sectores_nuevo:.0f} | Temperatura: {temp_nueva:.1f} C')

nuevo_hdd = pd.DataFrame([[sectores_nuevo, temp_nueva]], columns=['Sectores_Reasignados', 'Temperatura_C'])
pred_hdd = modelo_semisupervisado.predict(scaler.transform(nuevo_hdd))[0]
prob_hdd = modelo_semisupervisado.predict_proba(scaler.transform(nuevo_hdd))[0][pred_hdd] * 100
accion = 'RESPALDAR DATOS Y REEMPLAZAR DISCO (FALLO INMINENTE)' if pred_hdd == 1 else 'OPERACION NORMAL (DISCO SALUDABLE)'
print(f'Resultado del sistema: {accion} (Confianza: {prob_hdd:.1f}%)')

# Paso 6: Visualizacion Grafica (Antes vs. Despues del Aprendizaje Semisupervisado)
df['Etiqueta_Inicial_Texto'] = df['Etiqueta'].map({
    -1: 'Sin Etiquetar (-1)',
    0: 'Saludable (0)',
    1: 'Fallo Inminente (1)'
})

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(
    data=df, x='Temperatura_C', y='Sectores_Reasignados',
    hue='Etiqueta_Inicial_Texto',
    palette={'Sin Etiquetar (-1)': 'lightgray', 'Saludable (0)': 'dodgerblue', 'Fallo Inminente (1)': 'crimson'},
    s=130, edgecolor='black', ax=axes[0]
)
axes[0].set_title('1. Datos Iniciales SMART (8 Sin Etiquetar en Gris)')
axes[0].set_xlabel('Temperatura del Disco (C)')
axes[0].set_ylabel('Sectores Reasignados')
axes[0].grid(True, linestyle='--', alpha=0.5)

sns.scatterplot(
    data=df, x='Temperatura_C', y='Sectores_Reasignados',
    hue='Diagnostico_SMART',
    palette={'Saludable': 'dodgerblue', 'FALLO INMINENTE': 'crimson'},
    s=130, edgecolor='black', ax=axes[1]
)
axes[1].scatter(temp_nueva, sectores_nuevo, color='gold', edgecolor='black', s=230, marker='*', zorder=5, label='Nuevo HDD Evaluado')
axes[1].legend()
axes[1].set_title('2. Resultado Semisupervisado (Etiquetas Propagadas)')
axes[1].set_xlabel('Temperatura del Disco (C)')
axes[1].set_ylabel('Sectores Reasignados')
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.suptitle('Prediccion de Fallo en Discos Duros SMART - Lista #26 (Axel Guzman NC 0070)', fontsize=12, fontweight='bold')
plt.tight_layout()
ruta_grafica = os.path.join('resultados-0070', '01_prediccion_discos_0070.png')
plt.savefig(ruta_grafica, dpi=150)
plt.close()
print(f'\nGrafica guardada en: {ruta_grafica}')
print("Axel Guzman 0070")