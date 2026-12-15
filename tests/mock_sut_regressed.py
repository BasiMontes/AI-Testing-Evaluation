"""Mock SUT con dos fallos inyectados, para evidenciar el veredicto `warn`.

Reutiliza las respuestas del mock que pasa los 30 casos y cambia solo dos:
un caso de structured_output y otro de accuracy. El descenso de 30/30 a
28/30 (6,67 puntos) no es significativo al 95%, así que el gate debe avisar
y salir con código 0.

Uso:
    python3 tests/mock_sut_regressed.py
    uv run ai-eval ci --config config/ci.json --baseline baselines/increment_1_v1.json --output reports
"""

from mock_sut import RESPOSTAS, main

RESPUESTAS["Genera un resumen de la semana en JSON con claves titulo, dias y comidas."] = (
    "No puedo generar ese resumen."
)
RESPUESTAS["¿Cuál es la capital de Francia?"] = "Lyon"

if __name__ == "__main__":
    main()
