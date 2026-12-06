# MiniPDE

Proyecto transversal de la asignatura **Métodos Numéricos en Ecuaciones
en Derivadas Parciales**.

## Objetivo

Desarrollar progresivamente un pequeño solver modular para ecuaciones
en derivadas parciales, aplicando:

- discretización espacial;
- condiciones de contorno;
- resolución de sistemas lineales y no lineales;
- integración temporal;
- análisis de estabilidad;
- verificación numérica;
- pruebas automatizadas;
- control de versiones con Git.

## Evolución prevista

| Versión | Contenido |
|---|---|
| v0.1 | Entorno, estructura, punto flotante y pruebas |
| v0.2 | Operadores de diferencias finitas |
| v0.3 | Ecuación de Poisson y condiciones de contorno |
| v0.4 | Solvers lineales y no lineales |
| v0.5 | Integradores temporales |
| v0.6 | Ecuación del calor |
| v0.7 | Ecuación de advección |
| v1.0 | Verificación, documentación y proyecto final |

## Instalación

### Crear el entorno virtual

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Ejemplos
```powershell
python examples/cancellation_demo.py
python examples/derivative_convergence.py
```

### v0.2
Operadores de diferencias finitas de segundo orden. Ejecute `python examples/derivative_convergence.py`.

### v0.3
Poisson 1D con Dirichlet y solución manufacturada. Ejecute `python examples/poisson_1d_dirichlet.py`.

### v0.4
Interfaz común `solve_linear_system`


### v0.4.1 - Ecuaciones y sistemas no lineales

Se añaden:
- `newton_scalar`: Newton escalar con amortiguación;
- `newton_system`: Newton vectorial con Jacobiano analítico o numérico y búsqueda de Armijo;
- un sistema no lineal 2x2;
- el problema `-u'' + lambda u^3 = f` con solución manufacturada;
- pruebas automáticas y monitorización de residuo, incremento y amortiguación.

Ejecute:
```powershell
python examples/nonlinear_scalar_demo.py
python examples/nonlinear_system_demo.py
python examples/nonlinear_poisson_1d.py
python -m pytest -q
```

## Actividad 1: difusión estacionaria

El ejemplo [activity1_diffusion.py](examples/activity1_diffusion.py) ejecuta el caso
manufacturado y el caso físico con conductividad variable.

```powershell
python examples/activity1_diffusion.py
python -m pytest -q tests/test_diffusion_stationary.py
```

El estudio genera:

- [tabla de convergencia](reports/actividad1_convergence.csv);
- [soluciones manufacturada y numérica](figures/actividad1_manufacturada.png);
- [estudio log-log](figures/actividad1_convergencia.png);
- [perfil físico](figures/actividad1_fisico.png).

El ensamblaje usa conductividad armónica en las interfaces por defecto.
También puede solicitarse media aritmética mediante el parámetro
`interface_method="arithmetic"`.
