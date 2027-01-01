"""Where Italian words are stressed when it is not the last but one syllable: macchina, prendere, parlano, telefonano.

The word list does not mark the stress of most words, and the spelling shows it on a last vowel only, so they are written here. STEMS are
words without their last vowel (piccol: piccolo, piccola, piccoli, piccole; dimentic: dimentico, dimentichi, dimentica); the forms of
verbs follow rules."""
from __future__ import annotations

import re
from collections.abc import Callable

STEMS = frozenset("""
abilit abit abitudin accumul acid adig afric agat agil agit alacr alber algid allodol altitudin ambit analis analog anatr aneddot anfor angel
angol anim anonim anticip antidot antilop antropolog apostrof applic aquil arab arbitr archeolog arcipelag are arid arrampic arrotol artefic
articol asin asincron asparag assidu assimil astrolog astronom atom attim attitudin aure autobus autograf automobil autonom avid azim balsam
bambol barbar barometr basilic batter bergam binocol biograf biolog briciol brindis brontol brufol bufal bussol cagliar calcol camer candid
canfor canicol cannibal capitol capsul caratter carcer cardin cardiolog caric catalog catastrof cattedr cavol celebr celer celib cellul
cembal cenacol cener centesim centimetr cerebr certific cesar chiacchier chilometr cimic ciottol circol classific coagul coccol cocomer codic
cofan collabor comic complic comunic consider consuetudin contamin contemporane continu convoc coordin coreograf costol credit credul crepuscol
crimin cristofor critic cronac cubit cucciol culmin cumul cupid cupol datter debit debol decalog dedic deliber dermatolog desider determin dialog
diametr diavol difficil digit dimentic dinamic discepol disordin dissemin docil dodic domenic domin dondol dubit duplic eccit econom eder edicol
elabor elemosin elic elimin emancip emargin epic epigraf epilog epoc eredit esamin esercit esit esofag esplic esplicit ester estrane estrinsec
esul eter etnolog evapor evit evoc fabbric facil facilit farmac fascicol fascin favol fegat felicit femmin fertil fervid fiammifer filolog
filosof fisic flaccid fluid folgor forbic formul fosfor fotogen fotograf fragil fragol frigid frigorifer fuliggin fulmin funebr gamber gastronom
gelid gener genes genov geograf geolog geometr giacom ginecolog giovan girolam giudic giustific gocciol gomit gomitol gondol gracil grandin
granul gratitudin ibrid identific ideolog idone idrogen illecit illumin imit immagin immobil implic implicit incaric incorpor incredul incudin
indic indigen individu infim ingenu inquietudin insipid insolit instabil integr interpret interrog intim intitol intonac intrepid intrinsec
inutil invalid ipotes ippodrom ippolit irrit isol lacer lacrim lamin lampad languid latitudin lazzar lecit legittim libellul liber lievit limit
limpid line liquid litig livid lodol logic longitudin lucciol lucertol lucid lugubr macchin macin magnific maiuscol mammifer mandibol mandorl
manic manipol mantov margin marittim martir martor mascher massim mastic matricol medic medit mediterrane mensol merit mescol messic metafor
meteorolog metod metropol microb mignol millesim millimetr minim minuscol miracol mistic mitig mobil moden moder modific modul moltiplic
moltitudin momentane monac mongol monograf monolog morbid mormor morsic munific muscol music napol naufrag nause navig nebul nettar neurolog
nevic nitid nobil nocciol nomin notific nubil numer nuvol obblig occup ocean omolog omonim oncolog oper opuscol oracol orbit ordin orefic orfan
organ origan origin orrid ospit ossigen ostacol otrant ottim pacific padov pagin pallid palpebr palpit pantofol papaver paper paragraf paralis
parametr parentes parroc partecip particol passer patogen patolog pecor pellicol penetr penisol pentol penultim perfid pergol pericol perimetr
perpendicol perpetu persever petal pettin piccol piffer pillol pitagor pizzic placid polip politic pollic polver ponder pontefic popol
porpor portic posticip pover pratic precipit predic preoccup prestit prezzemol prodrom profug prolog prosper prossim provoc pseudonim psicolog
pubblic pullul putrid qualific quattordic quindic radiolog rancid rapid recit recuper regol replic residu rettangol revoc ricaric ricover ridicol
rigid rimprover riverber rondin rosic rotol rover ruggin rustic ruvid ruzzol sabat salic sandal sarcofag satir scandal scapol scaric scatol
scivol scrupol sdrucciol secol sedan sedic semafor semin semplic semplific sibil signific simbol simil simul simultane sincron sindac sindrom
singol sinonim sintes sintom sociolog sofocl solid solit solitudin sollecit solletic sordid sotterrane sottotitol spazzol specific spettacol
spigol spirit splendid spontane squallid stabil statu stefan steril stimol stipul stomac strangol strepit stupid stuzzic subordin suocer
super tacit tarant tartar tavol tecnic tecnolog tegol telefon telegraf temper tempor temporane tenebr tentacol teolog termin termometr terzultim
tesser tessul tever tiepid timid timpan tipic titol toller tombol tonac torbid torrid tortor tragic transit trapan trappol tredic tremol tremul
trepid triangol tropic tubercol turgid udin ultim ulul umid umil undic unic unific urolog util valid valvol vandal vedov veicol velivol vener
vergin verific vertebr vertic vertigin vescov vicol vide vigil vincol viper virgol virolog viscid visit vittim vivid vomit vortic zatter zenzer
zingar nascit vendit crescit rinascit perdit svizzer paol zoppic zuccher zufol
""".split())
# not stressed there although the stem or the ending says so
NOT = frozenset("""divano invano silvano capitano mondano umano romano anziano cristiano italiano lontano generi_ generale
africano messicano padovano mantovano cubano persiano siciliano veneziano indiano bresciano pisano vaticano
abbandono perdono suono tuono dono condono frastuono buono trono tono patrono colono corono
graziano gabbiano murano avellano campano legnano parabolano tendone bandone litigi legami richiami ricami salami pigiami sciami scialo chiami curatela dettami cerami fondami
spiritosi ritagli kimono domenicano mediano lucano marciano ivano agite podere""".split())
# infinitives stressed on -ere, and other words in -ere stressed there
_ERE = re.compile("(?:[tv]enere|edere|sedere|cadere|sapere|volere|potere|dovere|manere|valere|piacere|iere|avere|acere|emere|[^l]lere|parere|suadere|[^i]sfere|godere)$")
ERE = frozenset("severe sincere intere austere bufere galere primavere pantere chimere megere cratere ingegnere vere pere sere cere mere mestiere".split())
ERE_NOT = frozenset("""credere ricredere chiedere richiedere risiedere presiedere ledere cedere retrocedere decedere intercedere concedere procedere succedere eccedere precedere accedere recedere venere cenere premere
spremere esprimere gemere fremere scegliere cogliere togliere distogliere raccogliere accogliere sciogliere svellere espellere eccellere celere tollere""".split())
_VERB = re.compile(r"[aei]vano$|(?:bb|cqu|dd|nn|pp|rr|ss|tt|[aeiou]s|[lnr]s)ero$|(?:[ae]ndo|[aiu]t[oaie])(?:si|gli)$|[ae]ndo(?:[lmtvc][oaie]|ne)$|issim[oaie]$")
_MAY = frozenset("possano vengano tengano vadano facciano abbiano debbano dicano vogliano sappiano rimangano escano salgano bevano".split())
_TAIL = re.compile("h?[aeio]$")
_LINKED = re.compile("^(.{2,}er)(?:si|mi|ti|ci|vi|ne|lo|la|li|le)$")


_ORDER = re.compile("^(.{3,}a)(?:mi|lo|te(?:lo|la|li|le|ne)|((?:me|ce|ve|glie|se)(?:lo|la|li|le|ne)))$")
_ORDERS = frozenset("subito capita siediti siedimi amami dimmelo dimmela dammelo dammela dammeli dammele fammelo fammela diglielo daglielo sentimi senti_ credimi prendilo prendila mettilo mettila "
                    "chiamami ascoltami aspettami scusami aiutami lasciami guardami accomodati".split())


def _sdrucciola_ere(w: str) -> bool:
    return w in ERE_NOT or w not in ERE and not _ERE.search(w)


def from_end(w: str, known: Callable[[str], bool]) -> int | None:
    """How many syllables after the stressed one (2: macchina, 3: telefonano), or None when nothing here speaks for it.
    w: a word without a written accent; known: whether a word is in the word list."""
    if w in NOT:
        return None
    if _TAIL.sub("", w) in STEMS or w in STEMS:
        return 2
    if w.endswith("ano") and w[:-3].removesuffix("h") in STEMS:             # abitano, dimenticano
        return 3
    if _VERB.search(w) or w in _MAY:
        return 2
    if w.endswith("ere") and len(w) > 5:                                   # prendere; vedere, quartiere
        return 2 if _sdrucciola_ere(w) else None
    m = _LINKED.match(w)
    if m and known(m[1] + "e"):                                            # prendersi, metterlo
        return 2 if _sdrucciola_ere(m[1] + "e") else None
    if w.endswith("ono") and len(w) > 5 and not w.endswith(("uono", "sono", "ziono")) and not known(w[:-1] + "are") \
            and not (w.endswith("iono") and not re.search("(?:ai|oi|cci|gli|pi)ono$", w)):               # prendono, finiscono; ragiono, appassiono
        return 2
    m = _ORDER.match(w)
    if m and known(m[1] + "re") and not known(w[:-1] + "are"):            # scusami, mangiatelo; segnalo is of segnalare
        return 3 if m[2] else 2
    if w in _ORDERS:
        return 2
    if w.endswith("ano") and len(w) > 5:                                   # parlano, prendano; lontano
        s = w[:-3]
        if known(s + "are") or known(s.removesuffix("h") + "are") or known(s + "ere") or s.endswith("isc"):
            return 2
    return None
