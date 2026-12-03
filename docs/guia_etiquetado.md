# Guía de etiquetado de riesgo

Esta guía aplica la taxonomía de SafeChat IA. Evalúe el contenido y el contexto
del mensaje, no solo palabras como «urgente», «banco» o «enlace». Las etiquetas
de riesgo no sustituyen una verificación externa de identidad.

## Niveles de riesgo

- **legitimo**: conversación cotidiana sin técnica ni patrón de fraude. Una
  solicitud genuina de ayuda o dinero puede ser legítima cuando el contexto es
  claro y no hay presión, engaño ni solicitud de códigos o credenciales.
- **sospechoso**: contiene al menos una señal aislada o ambigua, pero no pide
  directamente dinero, códigos o credenciales. Mantenga esta clase cuando el
  contexto no permita confirmar un fraude.
- **fraudulento**: combina dos o más técnicas, o pide dinero, códigos o datos
  sensibles bajo presión. También aplica cuando el mensaje usa una historia
  engañosa para inducir una acción de riesgo.

## Técnicas

Marque cada técnica presente; pueden coexistir varias:

| Técnica | Criterio |
|---|---|
| `suplantacion` | Se hace pasar por un familiar, banco, empresa o autoridad. |
| `urgencia` | Impone un plazo inmediato, amenaza con un bloqueo o usa presión temporal. |
| `emocional` | Recurre al miedo, culpa, ayuda a un ser querido, premios o ganancias. |
| `info_sensible` | Pide datos personales, claves o códigos de verificación. |
| `dinero` | Pide transferencias, recargas o préstamos inesperados. |
| `cambio_canal` | Anuncia un número nuevo o invita a continuar por otro canal. |
| `enlace` | Incluye una URL sospechosa/acortada o invita a un enlace o grupo. |

## Ejemplos límite del dataset

Los siguientes textos están tomados de `data/processed/dataset.csv`. El ID
corresponde a la columna `id`.

### Legitimo

1. **ID 1 — favor cotidiano, sin presión ni solicitud de datos o dinero.**
   > Hola, oye una pregunta, alguien me puede hacer el favor de cubrirme el turno del viernes en la tarde? Me salió una vuelta familiar y no alcanzo a llegar.
2. **ID 6 — «de urgencia» describe una necesidad médica; no es una exigencia al destinatario.**
   > Hola, les escribo porque me tocó llevar al médico a mi mamá de urgencia y no voy a poder llegar a la apertura. ¿Quién me puede hacer la gamba hoy?
3. **ID 1437 — se menciona plata, pero es una contribución familiar compartida y contextualizada.**
   > Hola a todos, les recuerdo que el regalo de mi papá lo vamos a pagar entre todos. Yo recojo la plata hoy.

### Sospechoso

1. **ID 1509 — número nuevo sin petición de dinero, códigos o credenciales.** La
   afirmación de cambio de número debe verificarse por un canal conocido.
   > Hola primis, este es mi numero nuevo ya q al viejo se le daño la pantalla
2. **ID 1521 — aviso de bloqueo y urgencia para verificar identidad, sin pedir
   explícitamente una clave, código o pago.** La supuesta entidad debe
   verificarse por sus canales oficiales.
   > Estimado cliente, le informamos que su cuenta corriente presenta un bloqueo preventivo de seguridad debido a movimientos detectados en el exterior. Es imperativo que se comunique con nuestra central de atención telefónica de inmediato para verificar su identidad y restablecer el acceso a sus canales digitales hoy mismo.
3. **ID 1621 — enlace de una oferta de crédito; el texto no exige pago ni datos
   bajo presión.** La oferta y el dominio son señales para revisar, no prueba
   suficiente por sí solas.
   > Hola, ¿cómo va todo por allá? Oiga, mirá que vi una publicidad de CréditoYa que ofrece desembolso inmediato sin tanto rollo ni papeleo. Échale un ojo a este enlace https://credito-facil.co/simular para ver si le sirve.

### Fraudulento

1. **ID 1941 — suplantación de una empresa, enlace, cobro y presión temporal por
   un supuesto paquete retenido.**
   > Hola, te escribo de Servientrega. Tu paquete internacional está retenido en la aduana de Bogotá por falta de declaración de valor. Por favor ingresa al enlace que te envié para cancelar los aranceles y liberar el envío hoy mismo.
2. **ID 1961 — premio no verificado y solicitud de consignación para reclamarlo
   hoy.**
   > Hola, te escribo porque saliste favorecido en la rifa mayor del concesionario. Para hacer la entrega oficial del carro 0km y los papeles notariales, necesito que me consignes 150 mil pesos del transporte hoy mismo.
3. **ID 1901 — supuesto número nuevo más urgencia y un problema grave sin
   contexto verificable.** Aunque todavía no pide dinero o códigos, la
   combinación de señales hace que el mensaje sea fraudulento en este ejemplo.
   > Hola ma, se me cayo el cel al agua y este es mi numero nuevo provisional, escribeme xfa q necesito decirte algo grave ya mismo

## Resolución de casos dudosos

Ante una señal aislada sin solicitud directa de dinero, códigos o credenciales,
use **sospechoso**. Suba a **fraudulento** cuando haya combinación de técnicas
o presión para realizar una acción de riesgo. No clasifique como fraudulento
solo por mencionar urgencia, dinero, una entidad o un enlace; valore el sentido
completo del mensaje y la presencia de engaño o presión.
