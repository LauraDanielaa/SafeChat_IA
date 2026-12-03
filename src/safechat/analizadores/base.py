"""Interfaz común para analizadores de mensajes."""

from abc import ABC, abstractmethod
from typing import Any


class Analizador(ABC):
    nombre: str

    @abstractmethod
    def clasificar(
        self,
        texto_anon: str,
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        """Clasifica el mensaje y devuelve el contrato del analizador."""
