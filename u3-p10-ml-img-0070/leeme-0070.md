# UIII Act 10: Aprendizaje Semisupervisado — Predicción de Fallo en Discos Duros (SMART)
- **Alumno:** Axel Guzman
- **Número de Control:** 0070
- **Número de Lista:** 26 (Ejercicio No. 26: Ciberseguridad, Redes y Sistemas — Discos Duros SMART)

---

## 1. Estructura de Carpetas y Archivos
![alt text](image-2.png)
```text
u3-p10-ml-img-0070/
├── datos-0070/
│   └── discos_duros-0070.csv
├── resultados-0070/
│   └── 01_prediccion_discos_0070.png
├── detector_discos-0070.py
├── requirements.txt
└── leeme-0070.md
```

---

## 2. Desarrollo Detallado Numerado Paso a Paso

1. **Configuración del entorno e importación de librerías:**
   Se utilizaron `numpy` y `pandas` para estructurar los parámetros SMART de los discos duros, `StandardScaler` para estandarizar las variables numéricas, `RandomForestClassifier` como modelo base y `SelfTrainingClassifier` para propagar etiquetas automáticamente.
2. **Generación del dataset SMART (`datos-0070/discos_duros-0070.csv`):**
   Se cargaron los 12 registros del Ejercicio #26 (`Disco_ID`, `Sectores_Reasignados`, `Temperatura_C`, `Etiqueta`), donde únicamente **4 discos** cuentan con diagnóstico inicial (`0 = Saludable` para `HDD-001` y `HDD-002`; `1 = Fallo Inminente` para `HDD-003` y `HDD-004`) y los **8 restantes** permanecen sin etiquetar (`-1`).
3. **Escalado de características (`StandardScaler`):**
   Dado que `Sectores_Reasignados` varía de `0` a `240` mientras que `Temperatura_C` oscila entre `33°C` y `62°C`, se estandarizaron ambas características a media $\mu = 0$ y desviación estándar $\sigma = 1$.
4. **Entrenamiento semisupervisado (`SelfTrainingClassifier`):**
   El algoritmo aprendió primero de los 4 discos diagnosticados y auto-etiquetó los 8 discos desconocidos (`-1`) al superar el umbral de confianza `threshold=0.85`.
5. **Validación de precisión y análisis de umbrales:**
   Se verificó el `accuracy_score` frente al estado real de los 12 discos (`100.00%` de acierto), se comparó el comportamiento con umbrales `0.95`, `0.85` y `0.60`, y se evaluó en tiempo real un nuevo disco con **190 sectores reasignados a 57.0 °C**.
6. **Visualización comparativa (Antes vs. Después):**
   Se generó la gráfica `01_prediccion_discos_0070.png` contrastando los 8 discos inicialmente sin etiquetar (gris) frente al diagnóstico propagado (`Saludable` en azul y `FALLO INMINENTE` en rojo).

---

## 3. Resultados Obtenidos en Consola
![alt text](image.png)
![alt text](image-1.png)
```text
=== 1. DATASET INICIAL DE DISCOS DUROS SMART (EJERCICIO #26) ===

   Disco_ID  Sectores_Reasignados  Temperatura_C  Etiqueta

0   HDD-001                     0             34         0

1   HDD-002                     1             36         0

2   HDD-003                   180             56         1

3   HDD-004                   220             60         1

4   HDD-005                     0             33        -1

5   HDD-006                     0             35        -1

6   HDD-007                     2             37        -1

7   HDD-008                     1             34        -1

8   HDD-009                   195             58        -1

9   HDD-010                   240             62        -1

10  HDD-011                   170             55        -1

11  HDD-012                   210             59        -1



Resumen de etiquetas iniciales:

Etiqueta

Sin Etiquetar (-1)     8

Saludable (0)          2

Fallo Inminente (1)    2

Name: count, dtype: int64



=== 2. AUTO-ENTRENAMIENTO SEMISUPERVISADO (THRESHOLD = 0.85) ===

End of iteration 1, added 8 new labels.



=== 3. DIAGNOSTICO FINAL TRAS PROPAGAR ETIQUETAS ===

   Disco_ID  Sectores_Reasignados  ...  Prediccion_Final Diagnostico_SMART

0   HDD-001                     0  ...                 0         Saludable

1   HDD-002                     1  ...                 0         Saludable

2   HDD-003                   180  ...                 1   FALLO INMINENTE

3   HDD-004                   220  ...                 1   FALLO INMINENTE

4   HDD-005                     0  ...                 0         Saludable

5   HDD-006                     0  ...                 0         Saludable

6   HDD-007                     2  ...                 0         Saludable

7   HDD-008                     1  ...                 0         Saludable

8   HDD-009                   195  ...                 1   FALLO INMINENTE

9   HDD-010                   240  ...                 1   FALLO INMINENTE

10  HDD-011                   170  ...                 1   FALLO INMINENTE

11  HDD-012                   210  ...                 1   FALLO INMINENTE



[12 rows x 6 columns]



=== 4. PRECISION ALCANZADA CON SOLO 4 REGISTROS ETIQUETADOS ===

Accuracy Score: 100.00%



Comparacion de umbrales de confianza:

Threshold = 0.95 -> Iteraciones: 1 | Precision: 100.00%

Threshold = 0.85 -> Iteraciones: 1 | Precision: 100.00%

Threshold = 0.60 -> Iteraciones: 1 | Precision: 100.00%



=== 5. EVALUADOR DE DISCO DURO SMART EN TIEMPO REAL ===

Ingresa los sectores reasignados del disco: Evaluando disco de prueba -> Sectores Reasignados: 190 | Temperatura: 57.0 C

Resultado del sistema: RESPALDAR DATOS Y REEMPLAZAR DISCO (FALLO INMINENTE) (Confianza: 100.0%)



Grafica guardada en: resultados-0070\01_prediccion_discos_0070.png
```

---

## 4. Evidencia Gráfica (Antes vs. Después del Auto-Entrenamiento)
![Predicción de Fallo en Discos Duros SMART](./resultados-0070/01_prediccion_discos_0070.png)