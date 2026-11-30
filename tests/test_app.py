import os
import pytest
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
PAGINAS = ["Início", "Calendário", "Mapa", "Harmonização", "Análises", "Assistente", "Relatórios", "Aprenda"]


@pytest.mark.parametrize("pagina", PAGINAS)
def test_paginas_sem_erro(pagina):
    at = AppTest.from_file(APP, default_timeout=240)
    at.session_state["page"] = pagina
    at.run()
    assert not at.exception, at.exception


@pytest.mark.parametrize("tipo,regiao", [("Bioma", "Pantanal"), ("UF", "AC"), ("Área personalizada", "Brasil")])
def test_recortes(tipo, regiao):
    at = AppTest.from_file(APP, default_timeout=240)
    at.session_state["tipo"] = tipo
    at.session_state["regiao"] = regiao
    at.session_state["page"] = "Calendário"
    at.run()
    assert not at.exception, at.exception


def test_assistente_responde():
    at = AppTest.from_file(APP, default_timeout=240)
    at.session_state["page"] = "Assistente"
    at.run()
    at.button(key="ex0").click().run()
    assert not at.exception
    assert any("maior atividade" in m.value for m in at.markdown)
