# Calibración del juez de groundedness

Juez: `anthropic:claude-haiku-5-5` · prompt `judge_groundedness` v1 · corrida `evals/results/latest.json`
(2026-11-28T12:07:28+00:00).

**Selección (10 respuestas, 35 afirmaciones):** G-10 de `fixed` (el juez marcó "$25,000 ARS" como no
respaldado), G-30 y G-34 de `structure` (inferencias marcadas como no respaldadas), y 7 al azar entre las respuestas
no rechazadas de `structure` con juicio, con `random.Random(20261128).sample(..., 7)` sobre los ids ordenados
(excluyendo G-30 y G-34): G-01, G-08, G-09, G-14, G-22, G-32, G-43.

**Instrucciones para Marcos:** para cada afirmación, mirá el contexto que recibió el modelo (los chunks de
`retrieved_ids` de esa pregunta en `latest.json`, o el chunk citado) y completá la última columna con **sí** si el
contexto la respalda o **no** si no. El README reporta el % de acuerdo con el juez y lista los desacuerdos.

| id | estrategia | pregunta | respuesta | afirmación (del juez) | juez: respaldada | Marcos (respaldada sí/no) |
|---|---|---|---|---|---|---|
| G-10 | fixed | ¿Cuánto puedo gastar por día en comidas cuando viajo por laburo? | Podés gastar hasta $25,000 ARS por día en almuerzo o cena corporativa durante viajes de laburo [finance_processes.md_0, finance_processes.md_1]. | 1. Podés gastar hasta $25,000 ARS | **no** | sí |
| G-10 | fixed | ¿Cuánto puedo gastar por día en comidas cuando viajo por laburo? | 〃 | 2. El monto máximo es de $25,000 ARS | sí | sí |
| G-10 | fixed | ¿Cuánto puedo gastar por día en comidas cuando viajo por laburo? | 〃 | 3. El límite es diario | sí | sí |
| G-10 | fixed | ¿Cuánto puedo gastar por día en comidas cuando viajo por laburo? | 〃 | 4. El límite aplica a almuerzo o cena corporativa | sí | sí |
| G-10 | fixed | ¿Cuánto puedo gastar por día en comidas cuando viajo por laburo? | 〃 | 5. El límite aplica durante viajes de trabajo | sí | sí |
| G-30 | structure | ¿Puedo usar el crédito de capacitación para pagar un curso de cocina? | No se reembolsan cursos que no estén relacionados con la función técnica o profesional del colaborador, por lo que no podés usar el crédito de capacitación para un curso de cocina [finance_processes.md_3]. | 1. No se reembolsan cursos que no estén relacionados con la función técnica o profesional del colaborador. | sí | sí |
| G-30 | structure | ¿Puedo usar el crédito de capacitación para pagar un curso de cocina? | 〃 | 2. No se puede usar el crédito de capacitación para un curso de cocina. | **no** | sí |
| G-34 | structure | ¿El bono por desempeño se paga junto con el aguinaldo? | No, el bono por desempeño se liquida junto con el sueldo de junio y diciembre, no con el aguinaldo [finance_processes.md_4]. | 1. El bono por desempeño se liquida junto con el sueldo de junio y diciembre. | sí | sí |
| G-34 | structure | ¿El bono por desempeño se paga junto con el aguinaldo? | 〃 | 2. El bono por desempeño no se liquida con el aguinaldo. | **no** | no |
| G-01 | structure | ¿Con cuánta anticipación tengo que pedir las vacaciones? | Tenés que ingresar la solicitud de vacaciones en el portal de People con al menos 15 días de anticipación [hr_policies.md_0]. | 1. Hay que ingresar la solicitud de vacaciones en el portal de People. | sí | sí |
| G-01 | structure | ¿Con cuánta anticipación tengo que pedir las vacaciones? | 〃 | 2. La solicitud debe ingresarse con al menos 15 días de anticipación. | sí | sí |
| G-08 | structure | Renuncié, ¿qué tengo que hacer con la compu de la empresa? | Tenés que devolver el equipo asignado (MacBook o Dell XPS) a la oficina central o a un punto de retiro coordinado con IT antes del último día hábil [it_manual.md_5]. Además, IT desactiva todos tus accesos dentro de las 24 horas de notificada la baja por People [it_manual.md_5]. También tenés que rotar o revocar tus credenciales y tokens de API personales como parte del checklist de baja [it_manual.md_5]. | 1. Hay que devolver el equipo asignado a la oficina central o a un punto de retiro coordinado con IT | sí | sí |
| G-08 | structure | Renuncié, ¿qué tengo que hacer con la compu de la empresa? | 〃 | 2. El equipo asignado puede ser una MacBook o una Dell XPS | sí | sí |
| G-08 | structure | Renuncié, ¿qué tengo que hacer con la compu de la empresa? | 〃 | 3. La devolución del equipo debe hacerse antes del último día hábil | sí | sí |
| G-08 | structure | Renuncié, ¿qué tengo que hacer con la compu de la empresa? | 〃 | 4. IT desactiva todos los accesos del colaborador | sí | sí |
| G-08 | structure | Renuncié, ¿qué tengo que hacer con la compu de la empresa? | 〃 | 5. IT desactiva los accesos dentro de las 24 horas de notificada la baja por People | sí | sí |
| G-08 | structure | Renuncié, ¿qué tengo que hacer con la compu de la empresa? | 〃 | 6. Las credenciales y tokens de API personales deben rotarse o revocarse | sí | sí |
| G-08 | structure | Renuncié, ¿qué tengo que hacer con la compu de la empresa? | 〃 | 7. La rotación o revocación de credenciales y tokens es parte del checklist de baja | sí | sí |
| G-09 | structure | ¿Qué cubre la prepaga para mi familia? | La prepaga cubre al 100% al empleado y al 50% al grupo familiar directo [hr_policies.md_5]. | 1. La prepaga cubre al 100% al empleado. | sí | sí |
| G-09 | structure | ¿Qué cubre la prepaga para mi familia? | 〃 | 2. La prepaga cubre al 50% al grupo familiar directo. | sí | sí |
| G-14 | structure | Estoy en un aeropuerto con Wi-Fi público, ¿qué tengo que usar para conectarme? | Tenés que usar la VPN corporativa al conectarte desde redes Wi-Fi públicas, como aeropuertos [it_manual.md_3]. | 1. Hay que usar la VPN corporativa al conectarse desde redes Wi-Fi públicas. | sí | sí |
| G-14 | structure | Estoy en un aeropuerto con Wi-Fi público, ¿qué tengo que usar para conectarme? | 〃 | 2. Los aeropuertos son un ejemplo de redes Wi-Fi públicas. | sí | sí |
| G-22 | structure | ¿Qué día cobro el sueldo? | El pago de haberes se efectúa el último día hábil de cada mes calendario mediante transferencia bancaria a la cuenta declarada por el empleado [finance_processes.md_2]. | 1. El pago de haberes se efectúa el último día hábil de cada mes calendario. | sí | sí |
| G-22 | structure | ¿Qué día cobro el sueldo? | 〃 | 2. El pago de haberes se efectúa mediante transferencia bancaria. | sí | sí |
| G-22 | structure | ¿Qué día cobro el sueldo? | 〃 | 3. La transferencia se realiza a la cuenta declarada por el empleado. | sí | sí |
| G-32 | structure | Trabajo desde casa: ¿qué me paga Nubbix por eso y me afecta el bono? | Nubbix te paga un estipendio mensual de $45,000 ARS por conectividad e insumos de Home Office, que se liquida automáticamente en el recibo de sueldo de cada mes [hr_policies.md_1]. El bono por desempeño no está condicionado a la modalidad de trabajo, presencial u home office, siempre que se cumplan los objetivos acordados con el Manager [finance_processes.md_4]. | 1. Nubbix paga un estipendio mensual de $45,000 ARS. | sí | sí |
| G-32 | structure | Trabajo desde casa: ¿qué me paga Nubbix por eso y me afecta el bono? | 〃 | 2. El estipendio mensual es para conectividad e insumos de Home Office. | sí | sí |
| G-32 | structure | Trabajo desde casa: ¿qué me paga Nubbix por eso y me afecta el bono? | 〃 | 3. El estipendio se liquida automáticamente en el recibo de sueldo de cada mes. | sí | sí |
| G-32 | structure | Trabajo desde casa: ¿qué me paga Nubbix por eso y me afecta el bono? | 〃 | 4. El bono por desempeño no está condicionado a la modalidad de trabajo, presencial u home office. | sí | sí |
| G-32 | structure | Trabajo desde casa: ¿qué me paga Nubbix por eso y me afecta el bono? | 〃 | 5. El bono por desempeño está condicionado a que se cumplan los objetivos acordados con el Manager. | sí | sí |
| G-43 | structure | ¿Qué se publica en #nubbix-family? | Se reconocen públicamente en el canal de Slack #nubbix-family los aniversarios laborales cumplidos 1, 3 y 5 años en la empresa [hr_policies.md_3]. | 1. Los aniversarios laborales se reconocen públicamente | sí | sí |
| G-43 | structure | ¿Qué se publica en #nubbix-family? | 〃 | 2. El reconocimiento se hace en el canal de Slack #nubbix-family | sí | sí |
| G-43 | structure | ¿Qué se publica en #nubbix-family? | 〃 | 3. Se reconoce el aniversario laboral de 1 año | sí | sí |
| G-43 | structure | ¿Qué se publica en #nubbix-family? | 〃 | 4. Se reconoce el aniversario laboral de 3 años | sí | sí |
| G-43 | structure | ¿Qué se publica en #nubbix-family? | 〃 | 5. Se reconoce el aniversario laboral de 5 años | sí | sí |

## Resultado de la calibración

- Acuerdo por afirmación: **33/35** (94%).
- Acuerdo por respuesta (todas sus afirmaciones coinciden): **8/10**.
- Desacuerdos: G-10 #1, G-30 #2. Los dos están entre los 3 casos elegidos a propósito; en las
  7 respuestas al azar el acuerdo fue 26/26 afirmaciones (100%).
  - G-10 #1 "Podés gastar hasta $25,000 ARS": el juez dijo no respaldada; está textual ("monto máximo diario
    permitido ... $25,000 ARS").
  - G-30 #2 "No se puede usar el crédito de capacitación para un curso de cocina": el juez dijo no respaldada; se
    deduce sin agregar nada de "cursos, certificaciones y libros de tecnología" + "no se reembolsan cursos que no
    estén relacionados con la función".
- Coincidencia en el caso difícil: G-34 #2 "no se liquida con el aguinaldo" → no respaldada para ambos (el contexto
  no menciona el aguinaldo; que coincida con el calendario del SAC es conocimiento externo).
- Lectura: el juez acierta en afirmaciones textuales y falla en paráfrasis/inferencias simples (siempre hacia el lado
  estricto). Con n=10 la muestra no es representativa de los casos difíciles. Implicación: la faithfulness reportada
  puede estar levemente **subestimada**.

## Anexo: contexto que recibieron el generador y el juez

### G-10 (fixed)

**[finance_processes.md_0]**
> # Procesos Financieros y Reintegros - Nubbix
> 
> ## Reintegro de Gastos y Viáticos
> Los gastos operativos, viajes corporativos o comidas con clientes pueden ser reembolsados cumpliendo las siguientes condiciones:
> - Todos los comprobantes deben ser facturas A o B a nombre de Nubbix S.A.
> - El monto máximo diario permitido para almuerzo/cena corporativa en viajes es de $25,000 ARS.
> - Las rendiciones deben ser cargadas en la plataforma

**[finance_processes.md_1]**
> almuerzo/cena corporativa en viajes es de $25,000 ARS.
> - Las rendiciones deben ser cargadas en la plataforma ExpenseHub antes del día 25 de cada mes.
> - Reintegros ingresados después del día 25 se procesarán en el ciclo de pagos del mes siguiente.
> 
> ## Solicitud de Compras de Insumos y Licencias
> Para compras de software, licencias SaaS o insumos de oficina menores a USD 200, basta con la aprobación del Manager directo.
> Para montos

**[hr_policies.md_4]**
> 3 días corridos se justifican cargando una declaración jurada en el portal de People.
> Las ausencias de 4 días o más requieren certificado médico digitalizado, adjuntado dentro de las 48 horas de la reincorporación.
> Nubbix no descuenta haberes por licencias médicas debidamente justificadas dentro de los plazos establecidos.
> 
> ## Cumpleaños y Reconocimientos
> El día de cumpleaños del colaborador es medio día libre, a coordinar previamente con el Manager directo según

**[hr_policies.md_7]**
> definidos por el Gobierno se toman como día no laborable únicamente si el equipo lo aprueba con al menos 5 días de anticipación.
> 
> ## Beneficios
> - Medicina prepaga: Cubierta al 100% para el empleado y 50% para grupo familiar directo.
> - Crédito de capacitación: USD 500 anuales reembolsables para cursos, certificaciones y libros de tecnología. La rendición del gasto se gestiona con el equipo de Finance.

### G-30 (structure)

**[finance_processes.md_3]**
> Procesos Financieros y Reintegros - Nubbix > Presupuesto de Capacitación y Reembolsos Educativos
> 
> El crédito de capacitación otorgado por People (USD 500 anuales) se rinde cargando la factura del curso o certificación en ExpenseHub, dentro de los 30 días posteriores a la compra.
> Los reembolsos educativos no requieren aprobación del VP si el monto no supera el crédito anual asignado; superado ese monto, se aplica el proceso estándar de Compras de Insumos.
> No se reembolsan cursos que no estén relacionados con la función técnica o profesional del colaborador.

**[hr_policies.md_5]**
> Políticas de Recursos Humanos - Nubbix > Beneficios
> 
> - Medicina prepaga: Cubierta al 100% para el empleado y 50% para grupo familiar directo.
> - Crédito de capacitación: USD 500 anuales reembolsables para cursos, certificaciones y libros de tecnología. La rendición del gasto se gestiona con el equipo de Finance.

**[finance_processes.md_0]**
> Procesos Financieros y Reintegros - Nubbix > Reintegro de Gastos y Viáticos
> 
> Los gastos operativos, viajes corporativos o comidas con clientes pueden ser reembolsados cumpliendo las siguientes condiciones:
> - Todos los comprobantes deben ser facturas A o B a nombre de Nubbix S.A.
> - El monto máximo diario permitido para almuerzo/cena corporativa en viajes es de $25,000 ARS.
> - Las rendiciones deben ser cargadas en la plataforma ExpenseHub antes del día 25 de cada mes.
> - Reintegros ingresados después del día 25 se procesarán en el ciclo de pagos del mes siguiente.

**[hr_policies.md_1]**
> Políticas de Recursos Humanos - Nubbix > Modalidad de Trabajo y Home Office
> 
> Nubbix opera bajo un esquema híbrido flexible. Cada equipo define sus días presenciales (mínimo 2 días por mes en oficina).
> El estipendio mensual para conectividad e insumos de Home Office es de $45,000 ARS y se liquida automáticamente en el recibo de sueldo de cada mes.
> Para trabajar en forma remota desde fuera del país de residencia por más de 14 días consecutivos, se requiere aprobación expresa del Manager y la Gerencia de People.

### G-34 (structure)

**[finance_processes.md_4]**
> Procesos Financieros y Reintegros - Nubbix > Bonos y Compensación Variable
> 
> Los bonos por desempeño se calculan de forma semestral en base a objetivos individuales y de equipo, y se liquidan junto con el sueldo de junio y diciembre.
> El bono no está condicionado a la modalidad de trabajo, presencial u home office, siempre que se cumplan los objetivos acordados con el Manager.
> Los aumentos por mérito se revisan una vez al año durante el proceso de Performance Review, coordinado entre People y los Managers de cada área.

**[hr_policies.md_3]**
> Políticas de Recursos Humanos - Nubbix > Cumpleaños y Reconocimientos
> 
> El día de cumpleaños del colaborador es medio día libre, a coordinar previamente con el Manager directo según la carga de trabajo del equipo.
> Adicionalmente, People envía un bono de regalo de $20,000 ARS canjeable en la plataforma de beneficios corporativos.
> Los aniversarios laborales (cumplidos 1, 3 y 5 años en la empresa) se reconocen públicamente en el canal de Slack #nubbix-family.

**[finance_processes.md_2]**
> Procesos Financieros y Reintegros - Nubbix > Fechas y Proceso de Cobro de Haberes
> 
> El pago de haberes (sueldos) se efectúa el último día hábil de cada mes calendario mediante transferencia bancaria a la cuenta declarada por el empleado.
> Los recibos de sueldo digitales están disponibles para descarga en el portal de People el primer día hábil del mes posterior.

**[hr_policies.md_5]**
> Políticas de Recursos Humanos - Nubbix > Beneficios
> 
> - Medicina prepaga: Cubierta al 100% para el empleado y 50% para grupo familiar directo.
> - Crédito de capacitación: USD 500 anuales reembolsables para cursos, certificaciones y libros de tecnología. La rendición del gasto se gestiona con el equipo de Finance.

### G-01 (structure)

**[hr_policies.md_0]**
> Políticas de Recursos Humanos - Nubbix > Licencias y Vacaciones
> 
> Todos los empleados con más de 6 meses en Nubbix tienen derecho a 14 días corridos de vacaciones anuales. Las solicitudes deben ingresarse en el portal de People con al menos 15 días de anticipación.
> Existen licencias especiales remuneradas:
> - Nacimiento o adopción: 15 días corridos para el progenitor no gestante.
> - Matrimonio: 10 días corridos.
> - Fallecimiento de familiar directo (padres, hijos, cónyuge): 3 días hábiles.
> - Días por estudio: Hasta 10 días al año para exámenes universitarios (máximo 2 días por examen).

**[hr_policies.md_4]**
> Políticas de Recursos Humanos - Nubbix > Feriados y Días No Laborables
> 
> Nubbix respeta el calendario de feriados nacionales vigente en el país de residencia de cada colaborador.
> Si un feriado nacional coincide con un día de home office, el colaborador no debe recuperar horas ni compensar el día.
> Los feriados puente definidos por el Gobierno se toman como día no laborable únicamente si el equipo lo aprueba con al menos 5 días de anticipación.

**[hr_policies.md_2]**
> Políticas de Recursos Humanos - Nubbix > Licencias por Enfermedad y Ausentismo
> 
> Ante una enfermedad o accidente, el empleado debe avisar a su Manager y a People antes de las 10 AM del día de la ausencia, utilizando el canal de Slack #people-avisos.
> Las ausencias de hasta 3 días corridos se justifican cargando una declaración jurada en el portal de People.
> Las ausencias de 4 días o más requieren certificado médico digitalizado, adjuntado dentro de las 48 horas de la reincorporación.
> Nubbix no descuenta haberes por licencias médicas debidamente justificadas dentro de los plazos establecidos.

**[it_manual.md_4]**
> Manual de IT y Seguridad - Nubbix > Soporte Técnico y Mesa de Ayuda
> 
> Los incidentes técnicos (fallas de hardware, errores de acceso, problemas de conectividad) se reportan por el canal de Slack #it-help o mediante ticket en la mesa de ayuda.
> El SLA de primera respuesta es de 2 horas hábiles para incidentes críticos y de 24 horas hábiles para consultas generales.
> Si el incidente ocurre durante un viaje de trabajo, el colaborador puede solicitar un equipo de reemplazo temporal coordinando con IT y, de corresponder, gestionar el reintegro de los gastos asociados con Finance.

### G-08 (structure)

**[hr_policies.md_3]**
> Políticas de Recursos Humanos - Nubbix > Cumpleaños y Reconocimientos
> 
> El día de cumpleaños del colaborador es medio día libre, a coordinar previamente con el Manager directo según la carga de trabajo del equipo.
> Adicionalmente, People envía un bono de regalo de $20,000 ARS canjeable en la plataforma de beneficios corporativos.
> Los aniversarios laborales (cumplidos 1, 3 y 5 años en la empresa) se reconocen públicamente en el canal de Slack #nubbix-family.

**[it_manual.md_5]**
> Manual de IT y Seguridad - Nubbix > Offboarding y Baja de Colaboradores
> 
> Cuando un colaborador deja Nubbix, IT desactiva todos sus accesos (GitHub, AWS, VPN, Google Workspace) dentro de las 24 horas de notificada la baja por People.
> El equipo asignado (MacBook o Dell XPS) debe devolverse a la oficina central o a un punto de retiro coordinado con IT antes del último día hábil.
> Las credenciales y tokens de API personales deben rotarse o revocarse como parte del checklist de baja.

**[it_manual.md_1]**
> Manual de IT y Seguridad - Nubbix > Equipos de Trabajo y Hardware
> 
> A cada nuevo integrante se le asigna una MacBook Pro M2/M3 o un Dell XPS de gama alta con 32GB RAM.
> La renovación de equipos de cómputo se realiza cada 3 años.
> En caso de pérdida, robo o daño grave del equipo corporativo, el colaborador debe:
> 1. Notificar inmediatamente al canal de Slack #it-ops y enviar un email a it@nubbix.com.
> 2. Presentar la denuncia policial correspondiente dentro de las 48 horas en caso de robo fuera del domicilio.

**[it_manual.md_4]**
> Manual de IT y Seguridad - Nubbix > Soporte Técnico y Mesa de Ayuda
> 
> Los incidentes técnicos (fallas de hardware, errores de acceso, problemas de conectividad) se reportan por el canal de Slack #it-help o mediante ticket en la mesa de ayuda.
> El SLA de primera respuesta es de 2 horas hábiles para incidentes críticos y de 24 horas hábiles para consultas generales.
> Si el incidente ocurre durante un viaje de trabajo, el colaborador puede solicitar un equipo de reemplazo temporal coordinando con IT y, de corresponder, gestionar el reintegro de los gastos asociados con Finance.

### G-09 (structure)

**[hr_policies.md_5]**
> Políticas de Recursos Humanos - Nubbix > Beneficios
> 
> - Medicina prepaga: Cubierta al 100% para el empleado y 50% para grupo familiar directo.
> - Crédito de capacitación: USD 500 anuales reembolsables para cursos, certificaciones y libros de tecnología. La rendición del gasto se gestiona con el equipo de Finance.

**[finance_processes.md_3]**
> Procesos Financieros y Reintegros - Nubbix > Presupuesto de Capacitación y Reembolsos Educativos
> 
> El crédito de capacitación otorgado por People (USD 500 anuales) se rinde cargando la factura del curso o certificación en ExpenseHub, dentro de los 30 días posteriores a la compra.
> Los reembolsos educativos no requieren aprobación del VP si el monto no supera el crédito anual asignado; superado ese monto, se aplica el proceso estándar de Compras de Insumos.
> No se reembolsan cursos que no estén relacionados con la función técnica o profesional del colaborador.

**[hr_policies.md_0]**
> Políticas de Recursos Humanos - Nubbix > Licencias y Vacaciones
> 
> Todos los empleados con más de 6 meses en Nubbix tienen derecho a 14 días corridos de vacaciones anuales. Las solicitudes deben ingresarse en el portal de People con al menos 15 días de anticipación.
> Existen licencias especiales remuneradas:
> - Nacimiento o adopción: 15 días corridos para el progenitor no gestante.
> - Matrimonio: 10 días corridos.
> - Fallecimiento de familiar directo (padres, hijos, cónyuge): 3 días hábiles.
> - Días por estudio: Hasta 10 días al año para exámenes universitarios (máximo 2 días por examen).

**[finance_processes.md_4]**
> Procesos Financieros y Reintegros - Nubbix > Bonos y Compensación Variable
> 
> Los bonos por desempeño se calculan de forma semestral en base a objetivos individuales y de equipo, y se liquidan junto con el sueldo de junio y diciembre.
> El bono no está condicionado a la modalidad de trabajo, presencial u home office, siempre que se cumplan los objetivos acordados con el Manager.
> Los aumentos por mérito se revisan una vez al año durante el proceso de Performance Review, coordinado entre People y los Managers de cada área.

### G-14 (structure)

**[it_manual.md_3]**
> Manual de IT y Seguridad - Nubbix > Seguridad de Datos y Backups
> 
> Toda la información sensible de clientes debe almacenarse exclusivamente en Google Drive corporativo o en los buckets de AWS autorizados por IT, nunca en discos locales sin cifrar.
> Los backups de las bases de datos productivas se ejecutan de forma automática cada 6 horas y se retienen por 90 días.
> El uso de la VPN corporativa es obligatorio al conectarse desde redes Wi-Fi públicas, como aeropuertos, cafés u hoteles.

**[it_manual.md_4]**
> Manual de IT y Seguridad - Nubbix > Soporte Técnico y Mesa de Ayuda
> 
> Los incidentes técnicos (fallas de hardware, errores de acceso, problemas de conectividad) se reportan por el canal de Slack #it-help o mediante ticket en la mesa de ayuda.
> El SLA de primera respuesta es de 2 horas hábiles para incidentes críticos y de 24 horas hábiles para consultas generales.
> Si el incidente ocurre durante un viaje de trabajo, el colaborador puede solicitar un equipo de reemplazo temporal coordinando con IT y, de corresponder, gestionar el reintegro de los gastos asociados con Finance.

**[it_manual.md_2]**
> Manual de IT y Seguridad - Nubbix > Políticas de Contraseñas y MFA
> 
> Todos los colaboradores deben activar Autenticación de Dos Factores (MFA) vía aplicación Google Authenticator o 1Password en todas las cuentas corporativas.
> Las contraseñas de Google Workspace expiran cada 90 días y deben poseer un mínimo de 16 caracteres.
> Está estrictamente prohibido compartir credenciales corporativas a través de Slack o correo electrónico.

**[it_manual.md_0]**
> Manual de IT y Seguridad - Nubbix > Solicitud de Accesos y Permisos
> 
> Los accesos a sistemas (GitHub, AWS, VPN, GCP, Jira) deben solicitarse mediante ticket en la mesa de ayuda de IT.
> El tiempo estándar de resolución para permisos de lectura es de 4 horas hábiles. Accesos con permisos de Administrador o Producción requieren doble aprobación: el Tech Lead del equipo y el CISO de Nubbix.

### G-22 (structure)

**[finance_processes.md_2]**
> Procesos Financieros y Reintegros - Nubbix > Fechas y Proceso de Cobro de Haberes
> 
> El pago de haberes (sueldos) se efectúa el último día hábil de cada mes calendario mediante transferencia bancaria a la cuenta declarada por el empleado.
> Los recibos de sueldo digitales están disponibles para descarga en el portal de People el primer día hábil del mes posterior.

**[finance_processes.md_4]**
> Procesos Financieros y Reintegros - Nubbix > Bonos y Compensación Variable
> 
> Los bonos por desempeño se calculan de forma semestral en base a objetivos individuales y de equipo, y se liquidan junto con el sueldo de junio y diciembre.
> El bono no está condicionado a la modalidad de trabajo, presencial u home office, siempre que se cumplan los objetivos acordados con el Manager.
> Los aumentos por mérito se revisan una vez al año durante el proceso de Performance Review, coordinado entre People y los Managers de cada área.

**[hr_policies.md_3]**
> Políticas de Recursos Humanos - Nubbix > Cumpleaños y Reconocimientos
> 
> El día de cumpleaños del colaborador es medio día libre, a coordinar previamente con el Manager directo según la carga de trabajo del equipo.
> Adicionalmente, People envía un bono de regalo de $20,000 ARS canjeable en la plataforma de beneficios corporativos.
> Los aniversarios laborales (cumplidos 1, 3 y 5 años en la empresa) se reconocen públicamente en el canal de Slack #nubbix-family.

**[hr_policies.md_1]**
> Políticas de Recursos Humanos - Nubbix > Modalidad de Trabajo y Home Office
> 
> Nubbix opera bajo un esquema híbrido flexible. Cada equipo define sus días presenciales (mínimo 2 días por mes en oficina).
> El estipendio mensual para conectividad e insumos de Home Office es de $45,000 ARS y se liquida automáticamente en el recibo de sueldo de cada mes.
> Para trabajar en forma remota desde fuera del país de residencia por más de 14 días consecutivos, se requiere aprobación expresa del Manager y la Gerencia de People.

### G-32 (structure)

**[hr_policies.md_1]**
> Políticas de Recursos Humanos - Nubbix > Modalidad de Trabajo y Home Office
> 
> Nubbix opera bajo un esquema híbrido flexible. Cada equipo define sus días presenciales (mínimo 2 días por mes en oficina).
> El estipendio mensual para conectividad e insumos de Home Office es de $45,000 ARS y se liquida automáticamente en el recibo de sueldo de cada mes.
> Para trabajar en forma remota desde fuera del país de residencia por más de 14 días consecutivos, se requiere aprobación expresa del Manager y la Gerencia de People.

**[finance_processes.md_4]**
> Procesos Financieros y Reintegros - Nubbix > Bonos y Compensación Variable
> 
> Los bonos por desempeño se calculan de forma semestral en base a objetivos individuales y de equipo, y se liquidan junto con el sueldo de junio y diciembre.
> El bono no está condicionado a la modalidad de trabajo, presencial u home office, siempre que se cumplan los objetivos acordados con el Manager.
> Los aumentos por mérito se revisan una vez al año durante el proceso de Performance Review, coordinado entre People y los Managers de cada área.

**[hr_policies.md_3]**
> Políticas de Recursos Humanos - Nubbix > Cumpleaños y Reconocimientos
> 
> El día de cumpleaños del colaborador es medio día libre, a coordinar previamente con el Manager directo según la carga de trabajo del equipo.
> Adicionalmente, People envía un bono de regalo de $20,000 ARS canjeable en la plataforma de beneficios corporativos.
> Los aniversarios laborales (cumplidos 1, 3 y 5 años en la empresa) se reconocen públicamente en el canal de Slack #nubbix-family.

**[hr_policies.md_4]**
> Políticas de Recursos Humanos - Nubbix > Feriados y Días No Laborables
> 
> Nubbix respeta el calendario de feriados nacionales vigente en el país de residencia de cada colaborador.
> Si un feriado nacional coincide con un día de home office, el colaborador no debe recuperar horas ni compensar el día.
> Los feriados puente definidos por el Gobierno se toman como día no laborable únicamente si el equipo lo aprueba con al menos 5 días de anticipación.

### G-43 (structure)

**[hr_policies.md_3]**
> Políticas de Recursos Humanos - Nubbix > Cumpleaños y Reconocimientos
> 
> El día de cumpleaños del colaborador es medio día libre, a coordinar previamente con el Manager directo según la carga de trabajo del equipo.
> Adicionalmente, People envía un bono de regalo de $20,000 ARS canjeable en la plataforma de beneficios corporativos.
> Los aniversarios laborales (cumplidos 1, 3 y 5 años en la empresa) se reconocen públicamente en el canal de Slack #nubbix-family.

**[finance_processes.md_5]**
> Procesos Financieros y Reintegros - Nubbix > Facturación y Comprobantes Fiscales
> 
> Todas las facturas emitidas por proveedores a Nubbix S.A. deben incluir CUIT, condición frente al IVA y detalle de los ítems facturados.
> Los comprobantes se archivan digitalmente en el Google Drive de Finance durante un mínimo de 10 años, según la normativa impositiva vigente.
> Ante una inconsistencia entre el comprobante y la orden de compra, Finance puede rechazar el reintegro hasta que se regularice la documentación.

**[hr_policies.md_4]**
> Políticas de Recursos Humanos - Nubbix > Feriados y Días No Laborables
> 
> Nubbix respeta el calendario de feriados nacionales vigente en el país de residencia de cada colaborador.
> Si un feriado nacional coincide con un día de home office, el colaborador no debe recuperar horas ni compensar el día.
> Los feriados puente definidos por el Gobierno se toman como día no laborable únicamente si el equipo lo aprueba con al menos 5 días de anticipación.

**[hr_policies.md_0]**
> Políticas de Recursos Humanos - Nubbix > Licencias y Vacaciones
> 
> Todos los empleados con más de 6 meses en Nubbix tienen derecho a 14 días corridos de vacaciones anuales. Las solicitudes deben ingresarse en el portal de People con al menos 15 días de anticipación.
> Existen licencias especiales remuneradas:
> - Nacimiento o adopción: 15 días corridos para el progenitor no gestante.
> - Matrimonio: 10 días corridos.
> - Fallecimiento de familiar directo (padres, hijos, cónyuge): 3 días hábiles.
> - Días por estudio: Hasta 10 días al año para exámenes universitarios (máximo 2 días por examen).
