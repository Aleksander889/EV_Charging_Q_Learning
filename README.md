# Elbillading med tabellbasert Q-learning

**DTE-2602 · Mappeprosjekt 1 · Forsterkningslæring**

Når lønner det seg å vente på billigere strøm? I dette prosjektet lærer en agent å lade en elbil før avreise. Denne README-en inneholder både den korte prosjektrapporten og en [veiledning for å kjøre forsøket](#kjør-prosjektet).

## Scenario og motivasjon

En elbil med et batteri på 60 kWh står tilkoblet i 12 timer. Målet er å nå minst 80 % batteri ved avreise til lavest mulig ladekostnad. Hver time kjenner agenten batterinivået, tiden til avreise og strømprisen den aktuelle timen.

Ved 75 % batteri og fire timer igjen kan det lønne seg å vente på en billigere time. Ved samme batterinivå og én time igjen må bilen lade nå for å nå målet. Dermed kan samme pris og batterinivå kreve ulike handlinger. Dette gjør ladingen til et sekvensielt beslutningsproblem der agenten kan lære av konsekvensene av tidligere valg.

## Modellering

En episode starter når bilen kobles til og slutter etter tolv steg på én time. Tabellen viser hvilken informasjon agenten har når den velger handling.

| Del av modellen | Verdier og begrunnelse |
|---|---|
| Tid til avreise | 12 til 1 timer ved valg av handling. Ved 0 timer avsluttes episoden. Tiden avgjør hvor lenge agenten kan utsette ladingen. |
| Batterinivå | Startnivået trekkes fra 20 til 70 % i steg på fem prosentpoeng. Batterinivået avgjør hvor mye energi som mangler. |
| Prisnivå | Hver time trekkes ett av tre like sannsynlige nivåer med priser på 0,60, 1,40 og 2,80 per kWh. Tre nivåer gir agenten gjentatte erfaringer med hver pris. |
| Handling | Vent, lad med 3 kW eller lad med 6 kW. Ladingen begrenses av ledig batterikapasitet. |

På én time gir 3 og 6 kW henholdsvis 3 og 6 kWh. Med et batteri på 60 kWh tilsvarer det 5 og 10 prosentpoeng. Startnivå og handlinger holder dermed batteriet på samme femprosentpoengs skala gjennom hele episoden. Fra 20 til 100 % finnes 17 batterinivåer. Med 12 beslutningstidspunkt og tre priser gir det høyst **612 beslutningstilstander**, eller 1 836 tilstand–handling-par. Enkelte kombinasjoner er utenfor rekkevidde, for eksempel 100 % ved ankomst.

Hver time får agenten en belønning lik minus strømprisen multiplisert med faktisk levert energi. I siste time kommer en bonus på 100 hvis målet er nådd. Ellers trekkes 10 per manglende kWh. Ved 75 % batteri mangler bilen 3 kWh til målet, og terminalstraffen blir 30.

## Agent og forsøksoppsett

Agenten lagrer tre Q-verdier for hver besøkte tilstand. Under trening velger den en tilfeldig handling med sannsynlighet ε og ellers handlingen med høyest Q-verdi. Etter hvert steg flyttes Q-verdien mot summen av umiddelbar belønning og diskontert beste Q-verdi i neste tilstand. Ved avreise brukes bare belønningen fra siste steg.

Forsøket bruker læringsrate α = 0,35 og diskonteringsfaktor γ = 0,95. Hver av tre varianter ble trent i 100 000 episoder med treningsseedene 5, 10, 15, 20 og 25:

- **Fast ε:** ε = 0,65 gjennom hele treningen.
- **ε-decay:** ε starter på 1,0, multipliseres med 0,9997 etter hver episode og har nedre grense 0,05. Hensikten er å prøve mange ladevalg tidlig og gradvis bruke det agenten har lært.
- **ε-decay med reset:** Samme nedtrapping, men ε settes tilbake til 1,0 etter 10 000 og 20 000 episoder. Q-tabellen beholdes, slik at agenten kan utforske på nytt med erfaringene fra tidligere episoder.

Ved hvert målepunkt ble en kopi av den trente agenten evaluert med ε = 0 og uten Q-oppdateringer. Alle fikk de samme 1 000 evalueringsscenarioene med seeds fra 50 000 til og med 50 999. En forskjell i ladekostnad kan dermed sammenlignes under de samme startnivåene og prisforløpene.

## Resultater

Fast ε lærte tidlig å nå batterimålet. Etter 2 000 treningsepisoder var måloppnåelsen 96,52 % med fast ε og 89,02 % for de to variantene med nedtrapping. Etter 5 000 episoder var andelene 100 % og 99,96 %.

![Læringskurver for måloppnåelse og belønning](results/figures/01_laeringskurver.png)

*Figur 1. Venstre panel viser tidlig måloppnåelse. Høyre panel viser gjennomsnittlig episodebelønning senere i treningen. De to variantene med nedtrapping følger samme forløp før første reset.*

Etter 100 000 episoder nådde alle de 15 trente policyene målet i hvert av de 1 000 scenarioene. Forskjellen lå da i ladekostnaden. Siden alle fikk bonusen på 100, er gjennomsnittlig ladekostnad lik 100 minus gjennomsnittlig episodebelønning.

| Treningsvariant | Episodebelønning, snitt ± SD | Ladekostnad, snitt | Nådde målet |
|---|---:|---:|---:|
| Fast ε | 81,10 ± 0,16 | 18,90 | 100 % |
| ε-decay | 81,56 ± 0,20 | 18,44 | 100 % |
| ε-decay med reset | 81,73 ± 0,17 | 18,27 | 100 % |

Hver trent policy bidrar med gjennomsnittet av sine 1 000 evalueringsepisoder. SD er utvalgsstandardavviket mellom de fem treningsseedenes gjennomsnitt innen hver variant. Varianten med reset brukte i snitt 0,63 mindre per episode enn fast ε.

![Gjennomsnittlig ladekostnad per treningsseed](results/figures/02_ladekostnad_per_seed.png)

*Figur 2. Sluttkostnaden per treningsseed viser hvor mye resultatet varierer mellom kjøringer av samme treningsvariant.*

## Hva lærte agenten?

Ved 75 % batteri er én time med 3 kW nok til å nå målet. Ved å holde batterinivået fast kan vi undersøke hvordan de trente policyene reagerer på pris og tid til avreise.

![Antall policyer som velger 3 kW ved 75 prosent batteri](results/figures/03_ladevalg_ved_75_prosent.png)

*Figur 3. Hver rute angir hvor mange av de 15 policyene som valgte 3 kW ved en gitt pris og tid til avreise.*

Med fire timer igjen valgte alle 15 policyene 3 kW ved lav pris og ventet ved middels og høy pris. Med én time igjen valgte alle 3 kW ved samtlige prisnivåer. Det valget gir mening også ved høyeste pris: De siste 3 kWh koster 8,40, mens det å vente gir en terminalstraff på 30 og tap av bonusen på 100.

## Begrensninger

Prisene trekkes uavhengig hver time. Modellen fanger derfor ikke opp sammenhengende perioder med høy eller lav strømpris. Avreisetidspunktet er kjent, og all kjøpt energi går til batteriet uten ladetap.

Målingene dekker tre trente Q-learning-varianter. Fast ε er også en lært policy som evalueres greedy. Datagrunnlaget inneholder ingen evaluering av en rent tilfeldig policy eller en regelbasert ladestrategi. Den påkrevde sammenligningen med disse to referansestrategiene gjenstår. Konklusjonen fra forsøket er at ε-decay med reset ga lavest gjennomsnittlig ladekostnad **blant de tre trente variantene**.

## Kjør prosjektet

Kjør kommandoene fra prosjektroten, der `main.py`, `config.py` og `plotting.py` ligger. Bruk et virtuelt miljø for prosjektet. Installer avhengighetene og start forsøket:

```bash
python -m pip install -r requirements.txt matplotlib
python main.py
```

`main.py` oppretter miljø og agent, kjører trenings- og evalueringsløkkene og kaller plottefunksjonen når alle kjøringene er ferdige. Miljøet i `ev_charging/environment.py` håndterer tilstand, lading, pris og belønning. Agenten i `ev_charging/agent.py` velger handling og oppdaterer Q-tabellen. Modellens standardverdier ligger i `config.py`. Eksperimentets parameterverdier og seeds settes i `main.py`.

Hver kjøring lagrer nye tabeller i en tidsstemplet mappe under `results/tables/`. Hver kombinasjon av variant og treningsseed har sin egen `training.csv`, `evaluation.csv` og `q_table.csv`. Figurene skrives til `results/figures/`.

**Gjenskap rapportfigurene uten ny trening.** Følgende kommando bruker de lagrede tabellene fra kjøringen som ligger til grunn for rapporten:

```bash
python -c "from pathlib import Path; from plotting import plot_results; plot_results(Path('results/tables/training_20261207_011259_972527'))"
```

**Kjør testene for miljøet og agenten:**

```bash
python -m pytest
```
