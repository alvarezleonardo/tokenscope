# tokenscope

> El paquete Python se llama `token-contador` (import `token_contador`) y el comando es `token-count`.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Models](https://img.shields.io/badge/models-19-orange)
![Providers](https://img.shields.io/badge/providers-7-purple)

**Analizá y compará tokens y costos entre los principales modelos LLM — desde la terminal, el navegador o tu código Python.**

Antes de enviar un prompt a producción, ¿sabés cuánto te va a costar? ¿Cabe en el contexto del modelo que elegiste? ¿Hay una alternativa 10x más barata con la misma ventana de contexto?

**tokenscope** responde esas preguntas en milisegundos.

---

## Características

- **19 modelos · 7 providers** — Anthropic, OpenAI, Google, Meta, Mistral, Cohere, Deepseek
- **Conteo exacto** para OpenAI (tiktoken o200k) y Anthropic (tokenizer real de Claude vía HF); estimación por ratio para el resto
- **Comparativa de costos** (entrada + salida asumida) ordenada de menor a mayor
- **Ventana de contexto** — indica si tu texto cabe en cada modelo
- **CLI** con salida en tabla, JSON o CSV
- **Web App** interactiva (FastAPI + HTMX, sin frameworks JS)
- **Librería Python** para integrar en tus scripts o notebooks
- **Modelos custom** — agregá los tuyos via `~/.token_contador/custom_models.yaml`
- **Precios actualizables** con un comando (scraper desde fuentes oficiales)

---

## Instalación

```bash
git clone https://github.com/alvarezleonardo/tokenscope
cd tokenscope
pip install -e ".[dev]"
```

---

## CLI

### Analizar un texto

```bash
token-count analyze "Explicame qué es una red neuronal"
```

```
                   Análisis — 33 chars · 500 tokens out asumidos
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━┓
┃ Modelo           ┃ Provider  ┃ Tokens ┃ Método ┃   Ctx max ┃ ¿Cabe? ┃ Costo total ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━┩
│ 💰 llama-3.1-8b  │ meta      │     9  │   ~    │   128,000 │   ✅   │   $0.000005 │
│ deepseek-v3      │ deepseek  │    10  │   ~    │    64,000 │   ✅   │   $0.000015 │
│ gpt-4o           │ openai    │     9  │   ✓    │   128,000 │   ✅   │   $0.005023 │
│ 📏 gemini-2.5-pr │ google    │     9  │   ~    │ 1,000,000 │   ✅   │   $0.005011 │
│ claude-haiku-4-5 │ anthropic │    10  │   ✓    │   200,000 │   ✅   │   $0.005010 │
│ claude-opus-4-8  │ anthropic │    10  │   ✓    │ 1,000,000 │   ✅   │   $0.012550 │
└──────────────────┴───────────┴────────┴────────┴───────────┴────────┴─────────────┘

💰 Más barato: llama-3.1-8b    📏 Mayor contexto: gemini-2.5-pro
```

### Filtrar providers

```bash
token-count analyze "tu prompt" --providers anthropic,openai
```

### Salida JSON (para scripts)

```bash
token-count analyze "tu prompt" --format json
```

```json
{
  "text_length": 10,
  "tokens_out_assumed": 500,
  "cheapest": "llama-3.1-8b",
  "largest_context": "gemini-2.5-pro",
  "by_model": {
    "gpt-4o": {
      "provider": "openai",
      "tokens": 3,
      "token_method": "exact",
      "context_window": 128000,
      "fits_in_context": true,
      "cost_total_usd": 0.005008
    }
  }
}
```

### Salida CSV

```bash
token-count analyze "tu prompt" --format csv > resultados.csv
```

### Listar modelos disponibles

```bash
token-count models
token-count models --provider anthropic
token-count models --min-context 500000   # modelos con ventana ≥ 500K tokens
```

### Actualizar precios desde fuentes oficiales

```bash
token-count refresh-prices                    # todos los providers
token-count refresh-prices --provider openai  # solo OpenAI
token-count refresh-prices --dry-run          # ver qué haría sin cambios
```

### Iniciar web app

```bash
token-count web
# → http://localhost:8000
```

---

## Web App

```bash
token-count web
```

Abrí `http://localhost:8000` — interfaz visual con tabla comparativa en tiempo real:

- Pegá tu texto en el textarea (contador de chars y tokens en vivo)
- Seleccioná providers con checkboxes
- Ajustá tokens de salida estimados
- La tabla se actualiza sin recargar la página (HTMX)
- Botón para actualizar precios desde fuentes oficiales

---

## Librería Python

```python
from token_contador import analyze, compare

# Analizar un texto contra todos los modelos
result = analyze("Hola, ¿cómo estás?")

print(result.cheapest)           # "llama-3.1-8b"
print(result.largest_context)    # "gemini-2.5-pro"
print(result.text_length)        # 18

# Ver resultado de un modelo específico
mr = result.by_model["gpt-4o"]
print(mr.tokens)                 # 7
print(mr.token_method)           # "exact"
print(mr.cost.total_usd)         # 0.005018
print(mr.fits_in_context)        # True

# Filtrar por providers
result = analyze("tu texto", providers=["anthropic", "openai"])

# Cambiar tokens de salida asumidos (default: 500)
result = analyze("tu texto", tokens_out=2000)

# Analizar modelos específicos
result = analyze("tu texto", model_ids=["gpt-4o", "claude-sonnet-4-6"])

# Comparar variantes de un prompt contra el mismo modelo
textos = [
    "Explicame microservicios",
    "Explicame microservicios en 3 párrafos con ejemplos prácticos",
]
results = compare(textos, model_id="gpt-4o")
for i, r in enumerate(results):
    print(f"Texto {i+1}: {r.by_model['gpt-4o'].tokens} tokens — ${r.by_model['gpt-4o'].cost.total_usd:.6f}")
```

---

## Providers incluidos

| Provider   | Modelos                                                    | Tokenizer            |
|------------|------------------------------------------------------------|----------------------|
| Anthropic  | claude-opus-4-8, claude-sonnet-4-6, claude-haiku-4-5       | Claude real (HF) ✓   |
| OpenAI     | gpt-5.5, gpt-5.4, gpt-5.4-nano, gpt-4o, gpt-4o-mini        | tiktoken o200k ✓     |
| Google     | gemini-2.5-pro, gemini-2.5-flash, gemini-2.0-flash        | estimado             |
| Meta       | llama-3.3-70b, llama-3.1-8b                                | HF / estimado        |
| Mistral    | mistral-large, mistral-small                               | HF / estimado        |
| Cohere     | command-r-plus, command-r                                  | estimado             |
| Deepseek   | deepseek-v3, deepseek-r1                                   | estimado             |

> **`~`** = conteo estimado (chars / ratio). **`✓`** = conteo exacto (tiktoken para OpenAI, tokenizer real de Claude para Anthropic).

---

## Agregar modelos custom

Creá `~/.token_contador/custom_models.yaml` con el mismo formato que `models.yaml`.
Los modelos custom se mezclan con los incluidos y aparecen en todos los comandos y la web app.

```yaml
models:
  - id: mi-modelo-interno
    provider: mi-empresa
    context_window: 32000
    tokenizer: estimated
    chars_per_token: 4.0
    input_per_1m: 0.50
    output_per_1m: 1.50
    cached_input_per_1m: null
    pricing_url: https://mi-empresa.com/pricing
    updated_at: "2026-04-09"
```

---

## Desarrollo

```bash
# Tests
pytest

# Tests con verbose
pytest -v

# Solo unit tests
pytest tests/unit/

# Solo CLI tests
pytest tests/test_cli.py
```

---

## Arquitectura

```
token_contador/
├── core/          # Librería pura: tokenizer, registry, pricing, scraper
├── cli/           # CLI Typer con Rich tables
├── web/           # FastAPI + Jinja2 + HTMX
└── data/          # models.yaml — catálogo de modelos y precios
```

El core es independiente — CLI y Web son clientes del mismo core.

---

## Licencia

MIT — ver [LICENSE](LICENSE).

---

Desarrollado por Leonardo Alvarez
