# Vendored modules

Modulos tomados de otros proyectos del autor, de los que dependen dos familias
de la suite. Se incluyen aqui porque **sin ellas el
paquete liberado no funciona fuera del entorno del autor** — 7 de los 19 casos
base (STHE y HEN, 58 de las 164 instancias) no cargarian.

| Archivo | Origen | Usado por |
|---|---|---|
| `config_case_studies.py`, `sthe_model.py`, `wdro_core.py`, `tube_diameters.py` | proyecto STHE-Wasserstein del autor | familia STHE (Bell-Delaware de Taborek segun Serth & Lestina 2014; formulacion compacta de Serna & Jimenez 2005) |
| `case_studies.py` | proyecto X1 (DRO-HENS) del autor | familia HEN (2H2C: ejemplo 1 de Yee & Grossmann 1990; 3H3C y 5H5C construidas por los autores, ver nota abajo) |
| `det_hens.py`, `solver_config.py` | proyecto X1 (DRO-HENS) del autor | cross-check MILP (`x1_milp_solve.py`); requieren pyomo y highspy |

`config_case_studies.py`, `wdro_core.py`, `tube_diameters.py`, `case_studies.py`,
`det_hens.py` y `solver_config.py` son copias literales. `sthe_model.py` se adapto
para la suite (md5 `ecaa0cce462e85d80f735cf7f3a86bd4`): el lado coraza usa los
factores de correccion y las caidas de presion de Taborek segun Serth y Lestina
(2014), ec. 6.7 a 6.16 y 6.52 a 6.57, incluidas sus formas laminares (Re_s < 100),
con a1 = 1.498 en el arreglo de 45 grados con 10 < Re_s <= 100 y b2 = +0.022 en el
de 90 grados con 10^3 < Re_s <= 10^4 (ver la nota sobre las tablas de
coeficientes, abajo). Sus opciones `smooth_regimes` y `props_of_T` no se usan en
la suite. El cargador de STHE usa solo esta copia; el de HEN la prefiere y cae al
proyecto original si esta presente.

## Procedencia verificada (2026-11-15)

Cotejo contra los articulos originales, que aporto el autor:

- 2H2C coincide con el ejemplo 1 de Yee & Grossmann (1990), que ellos toman de Linnhoff
  et al. (1982): corrientes, vapor a 450 K, agua de 293 a 313 K y precios de servicios
  (80 y 20). El costo de los intercambiadores (cargo fijo y area lineal) es nuestro.
- 3H3C no es ninguno de los seis ejemplos de Bjork & Westerlund (2002), que van de 1x2 a
  2x4 corrientes. Solo los precios de servicios (110 y 10) coinciden con su ejemplo 3.
- 5H5C no coincide con el problema 10SP1 de Pho & Lapidus (1973) en ninguna corriente.

Los docstrings de `case_studies.py` ("adapted from ...") quedan superados por esta nota;
el archivo no se edita porque es la version exacta que produjo la evidencia.

Las tablas de coeficientes de Bell-Delaware que citan los comentarios de `sthe_model.py`
como "Kakac & Liu Table 8.6" son la tabla 9.6 (p. 401) de la 3.a edicion (2012); la de
Serth & Lestina (2014) es la tabla 6.1 (p. 201). Las dos imprimen a1 = 0.498 en el arreglo
de 45 grados con 10 < Re_s <= 100, lo que confirma la errata. Difieren en b2 del arreglo de
90 grados con 10^3 < Re_s <= 10^4 (Kakac +0.022, Serth 0.220); el modelo usa +0.022, el
unico valor que deja continuo el factor de friccion en los dos bordes de la banda.

## Cotejo de fuentes de STHE (2026-11-17)

- Glicerol del caso 4, con propiedades constantes a 75 C (la temperatura media). La
  densidad, la viscosidad y la conductividad coinciden dentro de 1 % con las tablas 6.4,
  6.12 y 6.43 de Gregory (1991), capitulo 6 de Jungermann y Sonntag (eds.), con la
  viscosidad interpolada en escala logaritmica. La tabla de viscosidad es la de Segur y
  Oberstar (1951). El calor especifico, 2560 J/(kg K), queda 1.8 % por debajo del valor a
  75 C de Perry (8.a ed., 2008, tabla 2-323). El comentario de `config_case_studies.py` que
  atribuye estas propiedades a la Glycerine Producers' Association y a Cheng (2008) queda
  superado por esta nota.
- Limites: 70 kPa de caida de presion en cada lado, velocidad en tubos de 0.5 a 3 m/s y
  L/D_s de 15 como maximo, de Lara-Montano et al. (2021), ec. 50 a 52.
- Costo: la tabla 2.1 de Smith (2016) esta en base enero de 2000 (CEPCI 391.1); el
  `cepci_ref` = 394 es el CEPCI anual de 2000 (394.1 en la tabla 9-9 de Perry, 8.a ed.).
- Lado tubos de `sthe_model.py`: 1.86 (Re Pr d_i/L)^(1/3) hasta Re = 2100 y la de Hausen
  hasta 1e5, las dos sin el factor (mu/mu_w)^0.14 de Serth y Lestina (2014), ec. 2.37 y
  2.38, que recomiendan la de Hausen solo hasta 1e4; desde 1e5, 0.023 Re^0.8 Pr^0.4
  (mu/mu_w)^0.14. Friccion de Fanning: 16/Re hasta 2100 y 0.046 Re^-0.2 por encima.

## Licencia

Codigo propio de los autores, reproducido aqui sin cambios; se distribuye bajo
los mismos terminos MIT del resto del paquete (`../../LICENSE`). Los datos de
caso que contienen provienen de las publicaciones citadas arriba y estan
atribuidos en el README principal y en el paper.
