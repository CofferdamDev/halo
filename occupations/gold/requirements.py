"""Gold tasks about what a role needs and about skills, from ESCO v1.2.1 only.

Produces, in English, Spanish and Portuguese, under out/gold/<task>/:

  role-requirements         occupation title -> the four requirement lists
  role-requirements-bucket  occupation title -> one of the four lists
  skill-relevance           occupation title + one skill -> essential | optional | unrelated
  skill-normalise           raw skill phrase (alternative or hidden label) -> ESCO skill
  skill-occupations         skill -> every occupation that needs it as essential
  skill-describe            skill -> its ESCO description (prose)
  skill-from-description    description with the skill's name masked -> skill

and under out/reports/:

  gold-requirements.json           what every rule dropped, and the class counts
  gold-requirements-scoring.jsonl  per eval row, what a scorer needs beyond
                                   `answer`: the uncapped lists and their held-out
                                   members, the breadth band of a skill-relevance
                                   pair, the label words a masked description keeps

Read from occupations, skills, occupationSkillRelations,
broaderRelationsOccPillar, broaderRelationsSkillPillar and skillSkillRelations.

Choices made here, all stated in the prompts where they shape the answer:

  * Requirement lists are ordered by how distinctive a skill is: the number of
    occupations ESCO links it to, ascending (ties: English label, then URI, so
    the order is the same in every language). They are capped at SKILL_CAP
    skills and KNOWLEDGE_CAP knowledge items; the scoring file has them whole.
  * A train answer never names a held-out concept: held-out skills are removed
    from a requirement list before capping, so most train lists are shorter
    than, or shifted against, ESCO's own. When fewer than MIN_KEPT of a true
    capped list survives, the train row would mislead: a single list
    (role-requirements-bucket) is then an eval row with the true list, and the
    occupation has no role-requirements row at all, because its other lists
    are train rows of the bucket task.
  * skill-occupations keeps the skills ESCO calls sector- or
    occupation-specific that are essential to MIN_OCCUPATIONS to OCCUPATION_CAP
    occupations, and always shows the whole list (most specific occupation
    first: deepest ESCO level, then fewest essential links). A train skill
    with some, but under half, of its occupations held out is left out.
  * A label that names more than one concept in its language is never an input.
  * skill-relevance uses skills linked to at most 100 occupations, in four
    breadth bands (BREADTH_BANDS). The 'unrelated' skills of an occupation
    mirror the bands of its essential and optional skills, so the breadth of a
    skill does not give the class away. They are never linked to the
    occupation, its broader or narrower occupations, nor one step (broader,
    narrower, related) from a skill that is. Up to 30 occupations wide they
    are the speciality of one sibling: essential to one occupation of the same
    ISCO minor group and linked to no other occupation of the sub-major group.
    From 31 to 100 they are skills no occupation of the whole sub-major group
    is linked to, where chance alone would give MIN_EXPECTED_LINKS links.
    ESCO's missing link is the gold: read by hand, about one 'unrelated' pair
    in seven is one a person could argue for.
  * A masked description is dropped when another label of the skill is still
    written in it, or when it opens with the mask and little text follows.
"""
import json
import re
from collections import Counter, defaultdict, namedtuple
from functools import lru_cache

from lib import esco
from lib.io import example, write_task
from lib.paths import ESCO_VERSION, LANGS, OUT, esco_csv
from lib.split import SPLITS, TRAIN, item_split, occ_split, pick, skill_split

SOURCE = "esco-" + ESCO_VERSION
REPORT_PATH = OUT / "reports" / "gold-requirements.json"
SCORING_PATH = OUT / "reports" / "gold-requirements-scoring.jsonl"

ROLE, BUCKET, RELEVANCE = "role-requirements", "role-requirements-bucket", "skill-relevance"
NORMALISE, OCCUPATIONS = "skill-normalise", "skill-occupations"
DESCRIBE, FROM_DESCRIPTION = "skill-describe", "skill-from-description"
TASKS = (ROLE, BUCKET, RELEVANCE, NORMALISE, OCCUPATIONS, DESCRIBE, FROM_DESCRIPTION)

SKILL_CAP, KNOWLEDGE_CAP = 12, 8
BUCKETS = (
    ("essential_skills", "essential", SKILL_CAP),
    ("essential_knowledge", "essential", KNOWLEDGE_CAP),
    ("optional_skills", "optional", SKILL_CAP),
    ("optional_knowledge", "optional", KNOWLEDGE_CAP),
)
BUCKET_CAP = {key: cap for key, _, cap in BUCKETS}
MIN_KEPT = 0.5  # share of a true capped list a train answer must keep
RELEVANCE_QUOTA = {"essential": 4, "optional": 3, "unrelated": 3}  # rows per occupation and language
BREADTH_BANDS = (3, 10, 30, 100)  # upper bounds; breadth = occupations ESCO links a skill to
SIBLING_BANDS = range(3)  # 'unrelated' skills of these bands come from a sibling occupation
FOREIGN_BANDS = range(3, len(BREADTH_BANDS))  # and of these, from outside the sub-major group
MIN_EXPECTED_LINKS = 2.0  # links chance would give a wide skill in a sub-major group that has none
SPECIFIC_REUSE = ("sector-specific", "occupation-specific")
NORMALISE_PER_SKILL = {"en": 2, "es": 2, "pt": 4}  # Portuguese has other labels for one skill in twelve
SAME_STEMS_ONE_IN = 3  # of the phrases that only inflect the label, the share ranked with the others
MIN_OCCUPATIONS, OCCUPATION_CAP = 2, 8
MASK = "____"
MIN_DESCRIPTION_WORDS = 8
MIN_WORDS_AFTER_OPENING_MASK = 15
KIND = {"skill/competence": "skill", "knowledge": "knowledge"}

INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u00ad\ufeff"))  # zero-width, soft hyphen, BOM
ITALIC = re.compile(r"</?i>")
PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
WORD = re.compile(r"[^\W\d_]+")
TOKEN = re.compile(r"[^\W_]+")

# key: the input strings, casefolded, for overlap checks; scoring: what a
# scorer needs beyond the answer (written to SCORING_PATH for eval rows).
Item = namedtuple("Item", "key row scoring", defaults=(None,))
Skill = namedtuple("Skill", "label english kind reuse description")

# Six instruction wordings per task and language; one is picked per item and
# followed by one of the six FORMATS wordings, so every prompt states the task
# and the exact output format. Spanish and Portuguese address the reader as
# 'tú' and 'tu' and say 'término preferente' and 'termo preferencial', as the
# occupation tasks do.
ASKS = {
    ROLE: {
        "en": (
            'What does the occupation "{title}" require according to ESCO?',
            "List the skills and knowledge that ESCO attaches to the role of {title}.",
            "Occupation: {title}\nGive its ESCO requirement profile: essential and optional skills, essential and optional knowledge.",
            'A recruiter needs the ESCO skill profile for "{title}". Provide it.',
            "Which skills and knowledge does someone working as {title} need, in ESCO terms?",
            'Using the ESCO classification, set out what the job "{title}" calls for.',
        ),
        "es": (
            "¿Qué requiere la ocupación «{title}» según ESCO?",
            "Enumera las capacidades y los conocimientos que ESCO asocia al puesto de {title}.",
            "Ocupación: {title}\nIndica su perfil de requisitos ESCO: capacidades y conocimientos, esenciales y optativos.",
            "Un técnico de selección necesita el perfil de capacidades ESCO de «{title}». Facilítalo.",
            "¿Qué capacidades y conocimientos necesita quien trabaja como {title}, en términos de ESCO?",
            "A partir de la clasificación ESCO, detalla lo que exige el trabajo de «{title}».",
        ),
        "pt": (
            "O que exige a profissão «{title}» segundo a ESCO?",
            "Enumera as aptidões e os conhecimentos que a ESCO associa à função de {title}.",
            "Profissão: {title}\nIndica o respetivo perfil de requisitos ESCO: aptidões e conhecimentos, essenciais e facultativos.",
            "Um técnico de recrutamento precisa do perfil de competências ESCO de «{title}». Apresenta-o.",
            "De que aptidões e conhecimentos precisa quem trabalha como {title}, nos termos da ESCO?",
            "Com base na classificação ESCO, descreve o que o trabalho de «{title}» exige.",
        ),
    },
    BUCKET: {
        "en": (
            'Which are {bucket} for the occupation "{title}" in ESCO?',
            "Occupation: {title}\nList only {bucket} that ESCO gives for it.",
            "For the role of {title}, name {bucket} according to ESCO.",
            'I only need {bucket} of "{title}" from ESCO, nothing else.',
            'Which items does ESCO place among {bucket} for the job "{title}"?',
            'Give {bucket} that ESCO lists for "{title}".',
        ),
        "es": (
            "¿Cuáles son {bucket} de la ocupación «{title}» en ESCO?",
            "Ocupación: {title}\nEnumera únicamente {bucket} que ESCO le atribuye.",
            "Para el puesto de {title}, indica {bucket} según ESCO.",
            "Solo necesito {bucket} de «{title}» según ESCO, nada más.",
            "¿Qué elementos figuran en ESCO entre {bucket} del trabajo de «{title}»?",
            "Dame {bucket} que ESCO asigna a «{title}».",
        ),
        "pt": (
            "Quais são {bucket} da profissão «{title}» na ESCO?",
            "Profissão: {title}\nEnumera apenas {bucket} que a ESCO lhe atribui.",
            "Para a função de {title}, indica {bucket} segundo a ESCO.",
            "Só preciso de saber {bucket} de «{title}» segundo a ESCO, mais nada.",
            "Que elementos constam na ESCO entre {bucket} do trabalho de «{title}»?",
            "Apresenta {bucket} que a ESCO associa a «{title}».",
        ),
    },
    RELEVANCE: {
        "en": (
            'In ESCO, how does "{skill}" relate to the occupation "{title}"?',
            "Occupation: {title}\nSkill or knowledge: {skill}\nClassify the link between them as ESCO does.",
            'Does someone working as {title} need "{skill}"? Judge it the way ESCO records it.',
            'Is "{skill}" essential, optional or unrelated for the role of {title} in ESCO?',
            'A candidate lists "{skill}". How relevant is that to a job as {title}, per ESCO?',
            'Check this pair against ESCO: role "{title}", skill or knowledge "{skill}".',
        ),
        "es": (
            "En ESCO, ¿qué relación tiene «{skill}» con la ocupación «{title}»?",
            "Ocupación: {title}\nCapacidad o conocimiento: {skill}\nClasifica el vínculo entre ambos como lo hace ESCO.",
            "¿Necesita «{skill}» quien trabaja como {title}? Valóralo tal como lo recoge ESCO.",
            "¿Es «{skill}» esencial, optativo o ajeno al puesto de {title} en ESCO?",
            "Una candidatura menciona «{skill}». ¿Qué relevancia tiene para un trabajo de {title}, según ESCO?",
            "Comprueba este par en ESCO: puesto «{title}», capacidad o conocimiento «{skill}».",
        ),
        "pt": (
            "Na ESCO, que relação tem «{skill}» com a profissão «{title}»?",
            "Profissão: {title}\nAptidão ou conhecimento: {skill}\nClassifica a ligação entre ambos tal como a ESCO o faz.",
            "Quem trabalha como {title} precisa de «{skill}»? Avalia de acordo com o que a ESCO regista.",
            "«{skill}» é essencial, facultativo ou alheio à função de {title} na ESCO?",
            "Uma candidatura menciona «{skill}». Que relevância tem para um trabalho de {title}, segundo a ESCO?",
            "Verifica este par na ESCO: função «{title}», aptidão ou conhecimento «{skill}».",
        ),
    },
    NORMALISE: {
        "en": (
            'Normalise this skill phrase to ESCO: "{phrase}"',
            'A CV mentions "{phrase}". Which ESCO skill or knowledge concept is that?',
            "Raw skill: {phrase}\nMap it to its ESCO concept.",
            'Find the ESCO preferred term for the skill written as "{phrase}".',
            'Someone describes a competence as "{phrase}". Give the matching ESCO entry.',
            'Standardise "{phrase}" against the ESCO skills classification.',
        ),
        "es": (
            "Normaliza esta expresión de capacidad según ESCO: «{phrase}»",
            "Un currículum menciona «{phrase}». ¿A qué capacidad o conocimiento de ESCO corresponde?",
            "Capacidad sin normalizar: {phrase}\nAsígnale su concepto ESCO.",
            "Busca el término preferente de ESCO para la capacidad escrita como «{phrase}».",
            "Alguien describe una competencia como «{phrase}». Indica la entrada de ESCO que le corresponde.",
            "Estandariza «{phrase}» conforme a la clasificación de capacidades de ESCO.",
        ),
        "pt": (
            "Normaliza esta expressão de competência segundo a ESCO: «{phrase}»",
            "Um currículo menciona «{phrase}». A que aptidão ou conhecimento da ESCO corresponde?",
            "Aptidão por normalizar: {phrase}\nAtribui-lhe o respetivo conceito ESCO.",
            "Encontra o termo preferencial da ESCO para a aptidão escrita como «{phrase}».",
            "Alguém descreve uma competência como «{phrase}». Indica a entrada da ESCO que lhe corresponde.",
            "Uniformiza «{phrase}» de acordo com a classificação de aptidões da ESCO.",
        ),
    },
    OCCUPATIONS: {
        "en": (
            'Which occupations need "{skill}" as an essential requirement in ESCO?',
            "Skill or knowledge: {skill}\nName the ESCO occupations for which it is essential.",
            'Who needs "{skill}"? List the occupations where ESCO marks it essential.',
            'In which jobs is "{skill}" a core requirement according to ESCO?',
            'Give the ESCO occupations that cannot do without "{skill}".',
            'For the skill or knowledge "{skill}", list the roles that require it as essential in ESCO.',
        ),
        "es": (
            "¿Para qué ocupaciones es «{skill}» un requisito esencial en ESCO?",
            "Capacidad o conocimiento: {skill}\nIndica las ocupaciones de ESCO para las que es esencial.",
            "¿Quién necesita «{skill}»? Enumera las ocupaciones en las que ESCO lo marca como esencial.",
            "¿En qué trabajos es «{skill}» un requisito básico según ESCO?",
            "Indica las ocupaciones de ESCO que no pueden prescindir de «{skill}».",
            "Para la capacidad o el conocimiento «{skill}», enumera los puestos que lo exigen como esencial en ESCO.",
        ),
        "pt": (
            "Para que profissões é «{skill}» um requisito essencial na ESCO?",
            "Aptidão ou conhecimento: {skill}\nIndica as profissões da ESCO para as quais é essencial.",
            "Quem precisa de «{skill}»? Enumera as profissões em que a ESCO o assinala como essencial.",
            "Em que trabalhos é «{skill}» um requisito fundamental segundo a ESCO?",
            "Indica as profissões da ESCO que não podem dispensar «{skill}».",
            "Para a aptidão ou o conhecimento «{skill}», enumera as funções que o exigem como essencial na ESCO.",
        ),
    },
    DESCRIBE: {
        "en": (
            'Describe the ESCO concept "{skill}".',
            'What does "{skill}" mean as a skill or knowledge item in ESCO?',
            'Write the definition of "{skill}" as it would appear in the ESCO classification.',
            "Skill or knowledge: {skill}\nExplain what it covers.",
            'A hiring manager asks what "{skill}" involves. Write a short ESCO-style description.',
            'Define the competence "{skill}" for a skills taxonomy.',
        ),
        "es": (
            "Describe el concepto de ESCO «{skill}».",
            "¿Qué significa «{skill}» como capacidad o conocimiento en ESCO?",
            "Redacta la definición de «{skill}» tal como aparecería en la clasificación ESCO.",
            "Capacidad o conocimiento: {skill}\nExplica qué abarca.",
            "Un responsable de contratación pregunta en qué consiste «{skill}». Escribe una descripción breve al estilo de ESCO.",
            "Define la competencia «{skill}» para una taxonomía de capacidades.",
        ),
        "pt": (
            "Descreve o conceito da ESCO «{skill}».",
            "O que significa «{skill}» enquanto aptidão ou conhecimento na ESCO?",
            "Redige a definição de «{skill}» tal como apareceria na classificação ESCO.",
            "Aptidão ou conhecimento: {skill}\nExplica o que abrange.",
            "Um responsável de recrutamento pergunta em que consiste «{skill}». Escreve uma descrição breve ao estilo da ESCO.",
            "Define a competência «{skill}» para uma taxonomia de competências.",
        ),
    },
    FROM_DESCRIPTION: {
        "en": (
            "Which ESCO skill or knowledge concept does this description define?\n\n{description}",
            "Description: {description}\n\nName the ESCO concept it describes.",
            "Read this ESCO description and identify the skill it belongs to:\n\n{description}",
            "An ESCO entry reads as follows.\n\n{description}\n\nWhat is the entry called?",
            "Find the ESCO skill that matches this text.\n\n{description}",
            "The text below is the description of one ESCO skill or knowledge item. Which one?\n\n{description}",
        ),
        "es": (
            "¿Qué capacidad o conocimiento de ESCO define esta descripción?\n\n{description}",
            "Descripción: {description}\n\nIndica el concepto de ESCO que describe.",
            "Lee esta descripción de ESCO e identifica la capacidad a la que pertenece:\n\n{description}",
            "Una entrada de ESCO dice lo siguiente.\n\n{description}\n\n¿Cómo se llama la entrada?",
            "Busca la capacidad de ESCO que corresponde a este texto.\n\n{description}",
            "El texto siguiente es la descripción de una capacidad o un conocimiento de ESCO. ¿Cuál es?\n\n{description}",
        ),
        "pt": (
            "Que aptidão ou conhecimento da ESCO é definido por esta descrição?\n\n{description}",
            "Descrição: {description}\n\nIndica o conceito da ESCO que ela descreve.",
            "Lê esta descrição da ESCO e identifica a aptidão a que pertence:\n\n{description}",
            "Uma entrada da ESCO diz o seguinte.\n\n{description}\n\nComo se chama a entrada?",
            "Encontra a aptidão da ESCO que corresponde a este texto.\n\n{description}",
            "O texto seguinte é a descrição de uma aptidão ou de um conhecimento da ESCO. Qual?\n\n{description}",
        ),
    },
}

# Six ways to state the output format per task and language: two sentences,
# a bullet list, a schema, a short form and one that explains ESCO's terms first.
FORMATS = {
    ROLE: {
        "en": (
            'Answer with one JSON object and nothing else, with exactly these keys: "essential_skills", "essential_knowledge", "optional_skills", "optional_knowledge". Each value is a list of ESCO preferred labels in English, or an empty list when ESCO has none. Essential means the occupation normally requires it; optional means it is needed only in some jobs, employers or countries. In each list put the most distinctive items first (those ESCO links to the fewest occupations) and stop at {skills} for the two skills lists and at {knowledge} for the two knowledge lists.',
            'Output format: JSON only, {"essential_skills": [...], "essential_knowledge": [...], "optional_skills": [...], "optional_knowledge": [...]}. The lists hold ESCO preferred skill and knowledge labels in English; "essential" items are usually required for the occupation, "optional" ones depend on the employer, the work context or the country. Give at most {skills} skills and {knowledge} knowledge items per list, the ones linked to the fewest ESCO occupations first; use [] where ESCO lists nothing.',
            'Return a single JSON object and no other text:\n- "essential_skills": up to {skills} skills ESCO marks as essential (normally required for the occupation)\n- "essential_knowledge": up to {knowledge} essential knowledge items\n- "optional_skills": up to {skills} skills ESCO marks as optional (needed only in some jobs, employers or countries)\n- "optional_knowledge": up to {knowledge} optional knowledge items\nEvery item is an ESCO preferred label in English. Within a list, start with the items ESCO links to the fewest occupations; write [] for a list ESCO leaves empty.',
            'JSON schema of the answer (send nothing else): {"essential_skills": [string, at most {skills}], "essential_knowledge": [string, at most {knowledge}], "optional_skills": [string, at most {skills}], "optional_knowledge": [string, at most {knowledge}]}. The strings are ESCO preferred labels in English. "essential" = normally required for the occupation; "optional" = required depending on the employer, the context or the country. Order each list from the most distinctive item (linked to the fewest occupations in ESCO) to the least; an empty list is [].',
            'Reply in JSON only. Keys, in this order: "essential_skills", "essential_knowledge", "optional_skills", "optional_knowledge". Values: lists of ESCO preferred labels in English, rarest first (linked to the fewest occupations in ESCO), at most {skills} skills or {knowledge} knowledge items, [] if there are none. Essential = normally required; optional = required in some jobs only.',
            'ESCO marks a skill or a knowledge item as essential when the occupation normally requires it and as optional when it is needed only in some jobs, employers or countries. Give the four lists as one JSON object, without any other text: "essential_skills", "essential_knowledge", "optional_skills", "optional_knowledge". Use the ESCO preferred labels in English, no more than {skills} per skills list and {knowledge} per knowledge list, beginning with the items linked to the fewest ESCO occupations. A list with nothing in it is [].',
        ),
        "es": (
            'Responde solo con un objeto JSON que tenga exactamente estas claves: "essential_skills", "essential_knowledge", "optional_skills", "optional_knowledge". Cada valor es una lista de términos preferentes de ESCO en español, o una lista vacía si ESCO no recoge ninguno. Esencial significa que la ocupación lo requiere normalmente; optativo, que solo hace falta en algunos puestos, empresas o países. En cada lista, pon primero los elementos más distintivos (los que ESCO vincula a menos ocupaciones) y no pases de {skills} en las dos listas de capacidades ni de {knowledge} en las dos de conocimientos.',
            'Formato de salida: únicamente JSON, {"essential_skills": [...], "essential_knowledge": [...], "optional_skills": [...], "optional_knowledge": [...]}. Las listas contienen términos preferentes de capacidades y conocimientos de ESCO en español; los elementos «essential» suelen ser necesarios para la ocupación y los «optional» dependen de la empresa, del contexto de trabajo o del país. Da como máximo {skills} capacidades y {knowledge} conocimientos por lista, primero los vinculados a menos ocupaciones de ESCO; usa [] donde ESCO no indique nada.',
            'Devuelve un único objeto JSON y ningún otro texto:\n- "essential_skills": hasta {skills} capacidades que ESCO marca como esenciales (normalmente necesarias para la ocupación)\n- "essential_knowledge": hasta {knowledge} conocimientos esenciales\n- "optional_skills": hasta {skills} capacidades que ESCO marca como optativas (necesarias solo en algunos puestos, empresas o países)\n- "optional_knowledge": hasta {knowledge} conocimientos optativos\nCada elemento es un término preferente de ESCO en español. Dentro de cada lista, empieza por los elementos que ESCO vincula a menos ocupaciones; escribe [] si ESCO deja la lista vacía.',
            'Esquema JSON de la respuesta (no envíes nada más): {"essential_skills": [cadena, {skills} como máximo], "essential_knowledge": [cadena, {knowledge} como máximo], "optional_skills": [cadena, {skills} como máximo], "optional_knowledge": [cadena, {knowledge} como máximo]}. Las cadenas son términos preferentes de ESCO en español. «essential» = normalmente necesario para la ocupación; «optional» = necesario según la empresa, el contexto o el país. Ordena cada lista del elemento más distintivo (vinculado a menos ocupaciones en ESCO) al menos distintivo; una lista vacía es [].',
            'Responde solo en JSON. Claves, en este orden: "essential_skills", "essential_knowledge", "optional_skills", "optional_knowledge". Valores: listas de términos preferentes de ESCO en español, primero los menos frecuentes (vinculados a menos ocupaciones en ESCO), {skills} capacidades o {knowledge} conocimientos como máximo, [] si no hay ninguno. Esencial = normalmente necesario; optativo = necesario solo en algunos puestos.',
            'ESCO marca una capacidad o un conocimiento como esencial cuando la ocupación lo requiere normalmente y como optativo cuando solo hace falta en algunos puestos, empresas o países. Da las cuatro listas en un solo objeto JSON, sin ningún otro texto: "essential_skills", "essential_knowledge", "optional_skills", "optional_knowledge". Usa los términos preferentes de ESCO en español, no más de {skills} por lista de capacidades ni de {knowledge} por lista de conocimientos, empezando por los elementos vinculados a menos ocupaciones de ESCO. Una lista sin elementos es [].',
        ),
        "pt": (
            'Responde apenas com um objeto JSON com exatamente estas chaves: "essential_skills", "essential_knowledge", "optional_skills", "optional_knowledge". Cada valor é uma lista de termos preferenciais da ESCO em português, ou uma lista vazia se a ESCO não indicar nenhum. Essencial significa que a profissão normalmente o exige; facultativo, que só é necessário em alguns postos de trabalho, empregadores ou países. Em cada lista, coloca primeiro os elementos mais distintivos (os que a ESCO liga a menos profissões) e não ultrapasses {skills} nas duas listas de aptidões nem {knowledge} nas duas de conhecimentos.',
            'Formato de saída: apenas JSON, {"essential_skills": [...], "essential_knowledge": [...], "optional_skills": [...], "optional_knowledge": [...]}. As listas contêm termos preferenciais de aptidões e conhecimentos da ESCO em português; os elementos «essential» são habitualmente necessários para a profissão e os «optional» dependem do empregador, do contexto de trabalho ou do país. Indica no máximo {skills} aptidões e {knowledge} conhecimentos por lista, primeiro os ligados a menos profissões da ESCO; usa [] onde a ESCO nada indicar.',
            'Devolve um único objeto JSON e nenhum outro texto:\n- "essential_skills": até {skills} aptidões que a ESCO assinala como essenciais (normalmente necessárias para a profissão)\n- "essential_knowledge": até {knowledge} conhecimentos essenciais\n- "optional_skills": até {skills} aptidões que a ESCO assinala como facultativas (necessárias apenas em alguns postos de trabalho, empregadores ou países)\n- "optional_knowledge": até {knowledge} conhecimentos facultativos\nCada elemento é um termo preferencial da ESCO em português. Dentro de cada lista, começa pelos elementos que a ESCO liga a menos profissões; escreve [] se a ESCO deixar a lista vazia.',
            'Esquema JSON da resposta (não envies mais nada): {"essential_skills": [string, {skills} no máximo], "essential_knowledge": [string, {knowledge} no máximo], "optional_skills": [string, {skills} no máximo], "optional_knowledge": [string, {knowledge} no máximo]}. As strings são termos preferenciais da ESCO em português. «essential» = normalmente necessário para a profissão; «optional» = necessário consoante o empregador, o contexto ou o país. Ordena cada lista do elemento mais distintivo (ligado a menos profissões na ESCO) para o menos distintivo; uma lista vazia é [].',
            'Responde apenas em JSON. Chaves, por esta ordem: "essential_skills", "essential_knowledge", "optional_skills", "optional_knowledge". Valores: listas de termos preferenciais da ESCO em português, primeiro os menos frequentes (ligados a menos profissões na ESCO), {skills} aptidões ou {knowledge} conhecimentos no máximo, [] se não houver nenhum. Essencial = normalmente necessário; facultativo = necessário apenas em alguns postos de trabalho.',
            'A ESCO assinala uma aptidão ou um conhecimento como essencial quando a profissão normalmente o exige e como facultativo quando só é necessário em alguns postos de trabalho, empregadores ou países. Apresenta as quatro listas num único objeto JSON, sem qualquer outro texto: "essential_skills", "essential_knowledge", "optional_skills", "optional_knowledge". Usa os termos preferenciais da ESCO em português, não mais de {skills} por lista de aptidões nem de {knowledge} por lista de conhecimentos, começando pelos elementos ligados a menos profissões da ESCO. Uma lista sem elementos é [].',
        ),
    },
    BUCKET: {
        "en": (
            'Reply with JSON only: {"{key}": [...]}, a list of ESCO preferred labels in English. {note} Put the most distinctive first (those ESCO links to the fewest occupations) and give at most {cap}.',
            'Output one JSON object with the single key "{key}", whose value is a list of at most {cap} ESCO preferred labels in English, ordered from the most distinctive (linked to the fewest ESCO occupations) down. {note}',
            'Format of the answer:\n- a JSON object, with nothing before or after it\n- one key, "{key}"\n- its value: a list of ESCO preferred labels in English, {cap} at most\n- order: the labels ESCO links to the fewest occupations come first\n{note}',
            'Answer schema: {"{key}": [string, ...]} with no more than {cap} strings, each an ESCO preferred label in English, sorted so that the items linked to the fewest ESCO occupations lead. No text outside the JSON. {note}',
            'JSON only: {"{key}": [...]}. ESCO preferred labels in English, {cap} at most, rarest first (linked to the fewest occupations). {note}',
            '{note} Return the answer as a JSON object whose only key is "{key}": a list of ESCO preferred labels in English that begins with the most distinctive item (the one linked to the fewest occupations in ESCO) and has {cap} entries at most. Write nothing else.',
        ),
        "es": (
            'Responde solo con JSON: {"{key}": [...]}, una lista de términos preferentes de ESCO en español. {note} Pon primero los más distintivos (los que ESCO vincula a menos ocupaciones) y da {cap} como máximo.',
            'Devuelve un único objeto JSON con la clave "{key}", cuyo valor es una lista de {cap} términos preferentes de ESCO en español como máximo, ordenados del más distintivo (vinculado a menos ocupaciones de ESCO) al menos distintivo. {note}',
            'Formato de la respuesta:\n- un objeto JSON, sin nada antes ni después\n- una sola clave, "{key}"\n- su valor: una lista de términos preferentes de ESCO en español, {cap} como máximo\n- orden: primero los términos que ESCO vincula a menos ocupaciones\n{note}',
            'Esquema de la respuesta: {"{key}": [cadena, ...]}, con {cap} cadenas como máximo, cada una un término preferente de ESCO en español, ordenadas de modo que vayan delante los elementos vinculados a menos ocupaciones de ESCO. Ningún texto fuera del JSON. {note}',
            'Solo JSON: {"{key}": [...]}. Términos preferentes de ESCO en español, {cap} como máximo, primero los menos frecuentes (vinculados a menos ocupaciones). {note}',
            '{note} Devuelve la respuesta en un objeto JSON cuya única clave sea "{key}": una lista de términos preferentes de ESCO en español que empiece por el elemento más distintivo (el vinculado a menos ocupaciones en ESCO) y tenga {cap} entradas como máximo. No escribas nada más.',
        ),
        "pt": (
            'Responde apenas com JSON: {"{key}": [...]}, uma lista de termos preferenciais da ESCO em português. {note} Coloca primeiro os mais distintivos (os que a ESCO liga a menos profissões) e indica {cap} no máximo.',
            'Devolve um único objeto JSON com a chave "{key}", cujo valor é uma lista de, no máximo, {cap} termos preferenciais da ESCO em português, ordenados do mais distintivo (ligado a menos profissões da ESCO) para o menos distintivo. {note}',
            'Formato da resposta:\n- um objeto JSON, sem nada antes nem depois\n- uma única chave, "{key}"\n- o seu valor: uma lista de termos preferenciais da ESCO em português, {cap} no máximo\n- ordem: primeiro os termos que a ESCO liga a menos profissões\n{note}',
            'Esquema da resposta: {"{key}": [string, ...]}, com {cap} strings no máximo, cada uma um termo preferencial da ESCO em português, ordenadas de modo a que fiquem à frente os elementos ligados a menos profissões da ESCO. Nenhum texto fora do JSON. {note}',
            'Apenas JSON: {"{key}": [...]}. Termos preferenciais da ESCO em português, {cap} no máximo, primeiro os menos frequentes (ligados a menos profissões). {note}',
            '{note} Devolve a resposta num objeto JSON cuja única chave seja "{key}": uma lista de termos preferenciais da ESCO em português que comece pelo elemento mais distintivo (o que está ligado a menos profissões na ESCO) e tenha {cap} entradas no máximo. Não escrevas mais nada.',
        ),
    },
    RELEVANCE: {
        "en": (
            'Answer with JSON only: {"relation": "essential" | "optional" | "unrelated"}. Use "essential" if ESCO lists it as normally required for the occupation, "optional" if ESCO lists it as needed only in some jobs, and "unrelated" if ESCO does not link it to the occupation.',
            'Return exactly one JSON object with the key "relation" and one of three values: "essential" (ESCO marks it as usually required for this occupation), "optional" (ESCO marks it as required depending on the employer, the context or the country) or "unrelated" (ESCO has no link between the two).',
            'Reply with a JSON object of the form {"relation": "..."} and nothing else. Allowed values:\n- "essential": ESCO lists it as normally required for the occupation\n- "optional": ESCO lists it as required in some jobs only, depending on the employer, the context or the country\n- "unrelated": ESCO does not link it to the occupation',
            'Answer schema: {"relation": string}, where the string is "essential", "optional" or "unrelated". "essential" and "optional" are the two kinds of link ESCO records between an occupation and a skill or knowledge item (normally required; required only in some jobs); "unrelated" means ESCO records no link. Output the JSON alone.',
            'JSON only: {"relation": "essential"}, {"relation": "optional"} or {"relation": "unrelated"} (unrelated = no link in ESCO; optional = needed only in some jobs).',
            'ESCO links an occupation to a skill or knowledge item either as "essential" (normally required) or as "optional" (needed depending on the employer, the context or the country); when there is no link, the answer is "unrelated". Give your answer as one JSON object with the single key "relation" and no other text.',
        ),
        "es": (
            'Responde solo con JSON: {"relation": "essential" | "optional" | "unrelated"}. Usa "essential" si ESCO lo recoge como requisito habitual de la ocupación, "optional" si ESCO lo recoge como necesario solo en algunos puestos y "unrelated" si ESCO no lo vincula a la ocupación.',
            'Devuelve exactamente un objeto JSON con la clave "relation" y uno de estos tres valores: "essential" (ESCO lo marca como normalmente necesario para esta ocupación), "optional" (ESCO lo marca como necesario según la empresa, el contexto o el país) o "unrelated" (ESCO no establece ningún vínculo entre ambos).',
            'Responde con un objeto JSON de la forma {"relation": "..."} y nada más. Valores admitidos:\n- "essential": ESCO lo recoge como normalmente necesario para la ocupación\n- "optional": ESCO lo recoge como necesario solo en algunos puestos, según la empresa, el contexto o el país\n- "unrelated": ESCO no lo vincula a la ocupación',
            'Esquema de la respuesta: {"relation": cadena}, donde la cadena es "essential", "optional" o "unrelated". «essential» y «optional» son las dos clases de vínculo que ESCO registra entre una ocupación y una capacidad o un conocimiento (normalmente necesario; necesario solo en algunos puestos); «unrelated» significa que ESCO no registra ningún vínculo. Escribe únicamente el JSON.',
            'Solo JSON: {"relation": "essential"}, {"relation": "optional"} o {"relation": "unrelated"} (unrelated = sin vínculo en ESCO; optional = necesario solo en algunos puestos).',
            'ESCO vincula una ocupación con una capacidad o un conocimiento como "essential" (normalmente necesario) o como "optional" (necesario según la empresa, el contexto o el país); cuando no hay vínculo, la respuesta es "unrelated". Da tu respuesta en un objeto JSON con la única clave "relation" y sin ningún otro texto.',
        ),
        "pt": (
            'Responde apenas com JSON: {"relation": "essential" | "optional" | "unrelated"}. Usa "essential" se a ESCO o indicar como requisito habitual da profissão, "optional" se a ESCO o indicar como necessário apenas em alguns postos de trabalho e "unrelated" se a ESCO não o ligar à profissão.',
            'Devolve exatamente um objeto JSON com a chave "relation" e um destes três valores: "essential" (a ESCO assinala-o como normalmente necessário para esta profissão), "optional" (a ESCO assinala-o como necessário consoante o empregador, o contexto ou o país) ou "unrelated" (a ESCO não estabelece qualquer ligação entre ambos).',
            'Responde com um objeto JSON da forma {"relation": "..."} e nada mais. Valores admitidos:\n- "essential": a ESCO indica-o como normalmente necessário para a profissão\n- "optional": a ESCO indica-o como necessário apenas em alguns postos de trabalho, consoante o empregador, o contexto ou o país\n- "unrelated": a ESCO não o liga à profissão',
            'Esquema da resposta: {"relation": string}, em que a string é "essential", "optional" ou "unrelated". «essential» e «optional» são os dois tipos de ligação que a ESCO regista entre uma profissão e uma aptidão ou um conhecimento (normalmente necessário; necessário apenas em alguns postos de trabalho); «unrelated» significa que a ESCO não regista qualquer ligação. Escreve apenas o JSON.',
            'Apenas JSON: {"relation": "essential"}, {"relation": "optional"} ou {"relation": "unrelated"} (unrelated = sem ligação na ESCO; optional = necessário apenas em alguns postos de trabalho).',
            'A ESCO liga uma profissão a uma aptidão ou a um conhecimento como "essential" (normalmente necessário) ou como "optional" (necessário consoante o empregador, o contexto ou o país); quando não há ligação, a resposta é "unrelated". Dá a tua resposta num objeto JSON com a única chave "relation" e sem qualquer outro texto.',
        ),
    },
    NORMALISE: {
        "en": (
            'Answer with JSON only, with these keys: "skill" (the ESCO preferred label in the language of the phrase, here English), "english" (the ESCO preferred label in English, here the same), "type" ("skill" for a skill or competence, "knowledge" for a knowledge item) and "reuse" (the ESCO reuse level: "transversal", "cross-sector", "sector-specific" or "occupation-specific").',
            'Return one JSON object: {"skill": ..., "english": ..., "type": ..., "reuse": ...}. "skill" is the ESCO preferred label in the phrase\'s language (English here) and "english" its English preferred label (identical here); "type" is "skill" or "knowledge"; "reuse" is how widely ESCO says it applies: "transversal", "cross-sector", "sector-specific" or "occupation-specific".',
            'Give the answer as a JSON object, with nothing before or after it:\n- "skill": the ESCO preferred label, in English\n- "english": the same English preferred label again (the two differ only for phrases in other languages)\n- "type": "skill" (a skill or competence) or "knowledge" (a knowledge item)\n- "reuse": the ESCO reuse level, one of "transversal", "cross-sector", "sector-specific", "occupation-specific"',
            'Answer schema (JSON, no other text): {"skill": "<ESCO preferred label in English>", "english": "<ESCO preferred label in English, the same string>", "type": "skill" | "knowledge", "reuse": "transversal" | "cross-sector" | "sector-specific" | "occupation-specific"}.',
            'JSON only, four keys: "skill" and "english" (both the ESCO preferred label in English), "type" ("skill" or "knowledge"), "reuse" ("transversal", "cross-sector", "sector-specific" or "occupation-specific").',
            'ESCO sorts its concepts into skills (competences included) and knowledge, and gives each a reuse level that says how widely it applies: transversal, cross-sector, sector-specific or occupation-specific. Reply with one JSON object and nothing else: "skill" is the ESCO preferred label in English, "english" repeats it, "type" is "skill" or "knowledge", and "reuse" is "transversal", "cross-sector", "sector-specific" or "occupation-specific".',
        ),
        "es": (
            'Responde solo con JSON, con estas claves: "skill" (el término preferente de ESCO en español), "english" (el término preferente de ESCO en inglés), "type" ("skill" si es una capacidad o competencia, "knowledge" si es un conocimiento) y "reuse" (el nivel de reutilización de ESCO: "transversal", "cross-sector", "sector-specific" u "occupation-specific").',
            'Devuelve un objeto JSON: {"skill": ..., "english": ..., "type": ..., "reuse": ...}. "skill" es el término preferente de ESCO en español y "english" el mismo en inglés; "type" vale "skill" (capacidad) o "knowledge" (conocimiento); "reuse" indica el alcance que ESCO le atribuye: "transversal", "cross-sector" (intersectorial), "sector-specific" (propia de un sector) u "occupation-specific" (propia de una ocupación).',
            'Da la respuesta como un objeto JSON, sin nada antes ni después:\n- "skill": el término preferente de ESCO, en español\n- "english": el término preferente de ESCO, en inglés\n- "type": "skill" (una capacidad o competencia) o "knowledge" (un conocimiento)\n- "reuse": el nivel de reutilización de ESCO, uno de "transversal", "cross-sector", "sector-specific", "occupation-specific"',
            'Esquema de la respuesta (JSON, sin más texto): {"skill": "<término preferente de ESCO en español>", "english": "<término preferente de ESCO en inglés>", "type": "skill" | "knowledge", "reuse": "transversal" | "cross-sector" | "sector-specific" | "occupation-specific"}.',
            'Solo JSON, cuatro claves: "skill" (término preferente de ESCO en español), "english" (término preferente de ESCO en inglés), "type" ("skill" o "knowledge"), "reuse" ("transversal", "cross-sector", "sector-specific" u "occupation-specific").',
            'ESCO divide sus conceptos en capacidades (incluidas las competencias) y conocimientos, y asigna a cada uno un nivel de reutilización que indica su alcance: transversal, intersectorial, propio de un sector o propio de una ocupación. Responde con un objeto JSON y nada más: "skill" es el término preferente de ESCO en español, "english" el de inglés, "type" vale "skill" o "knowledge", y "reuse" vale "transversal", "cross-sector", "sector-specific" u "occupation-specific", en ese mismo orden.',
        ),
        "pt": (
            'Responde apenas com JSON, com estas chaves: "skill" (o termo preferencial da ESCO em português), "english" (o termo preferencial da ESCO em inglês), "type" ("skill" se for uma aptidão ou competência, "knowledge" se for um conhecimento) e "reuse" (o nível de reutilização da ESCO: "transversal", "cross-sector", "sector-specific" ou "occupation-specific").',
            'Devolve um objeto JSON: {"skill": ..., "english": ..., "type": ..., "reuse": ...}. "skill" é o termo preferencial da ESCO em português e "english" o mesmo em inglês; "type" é "skill" (aptidão) ou "knowledge" (conhecimento); "reuse" indica o alcance que a ESCO lhe atribui: "transversal", "cross-sector" (intersetorial), "sector-specific" (específica de um setor) ou "occupation-specific" (específica de uma profissão).',
            'Dá a resposta como um objeto JSON, sem nada antes nem depois:\n- "skill": o termo preferencial da ESCO, em português\n- "english": o termo preferencial da ESCO, em inglês\n- "type": "skill" (uma aptidão ou competência) ou "knowledge" (um conhecimento)\n- "reuse": o nível de reutilização da ESCO, um de "transversal", "cross-sector", "sector-specific", "occupation-specific"',
            'Esquema da resposta (JSON, sem mais texto): {"skill": "<termo preferencial da ESCO em português>", "english": "<termo preferencial da ESCO em inglês>", "type": "skill" | "knowledge", "reuse": "transversal" | "cross-sector" | "sector-specific" | "occupation-specific"}.',
            'Apenas JSON, quatro chaves: "skill" (termo preferencial da ESCO em português), "english" (termo preferencial da ESCO em inglês), "type" ("skill" ou "knowledge"), "reuse" ("transversal", "cross-sector", "sector-specific" ou "occupation-specific").',
            'A ESCO divide os seus conceitos em aptidões (incluindo as competências) e conhecimentos, e atribui a cada um um nível de reutilização que indica o seu alcance: transversal, intersetorial, específico de um setor ou específico de uma profissão. Responde com um objeto JSON e nada mais: "skill" é o termo preferencial da ESCO em português, "english" o de inglês, "type" é "skill" ou "knowledge", e "reuse" é "transversal", "cross-sector", "sector-specific" ou "occupation-specific", por essa mesma ordem.',
        ),
    },
    OCCUPATIONS: {
        "en": (
            'Answer with JSON only: {"occupations": [...]}, a list of ESCO preferred occupation labels in English. List every occupation for which ESCO marks it essential ({cap} at most), the most specific occupations first (the narrowest in ESCO\'s hierarchy; among equals, those with the fewest essential requirements).',
            'Return one JSON object with the key "occupations": the ESCO preferred labels in English of all the occupations that need it as essential, never more than {cap}, ordered from the most specific occupation (deepest level of the ESCO hierarchy, then fewest essential requirements) to the most general.',
            'Format of the answer:\n- one JSON object and no other text\n- a single key, "occupations"\n- its value: the list of all such occupations ({cap} at most), each as its ESCO preferred label in English\n- order: the most specific occupations first (deepest in the ESCO hierarchy, then fewest essential requirements)',
            'Answer schema: {"occupations": [string, ...]}. Each string is the ESCO preferred label in English of an occupation that has it as an essential requirement; include all of them (there are no more than {cap}), the narrowest occupations in the ESCO hierarchy first and, among equally narrow ones, those with the fewest essential requirements. Output the JSON alone.',
            'JSON only: {"occupations": [...]}. All the occupations concerned ({cap} at most), as ESCO preferred labels in English, most specific first.',
            'It is essential to {cap} ESCO occupations at most: name them all. Use their ESCO preferred labels in English, start with the most specific occupation (the deepest in the ESCO hierarchy; when two are equally deep, the one with fewer essential requirements) and reply with nothing but a JSON object whose only key is "occupations".',
        ),
        "es": (
            'Responde solo con JSON: {"occupations": [...]}, una lista de términos preferentes de ocupaciones de ESCO en español. Incluye todas las ocupaciones para las que ESCO lo marca como esencial ({cap} como máximo), primero las más específicas (las de nivel más detallado en la jerarquía de ESCO; a igualdad, las que tienen menos requisitos esenciales).',
            'Devuelve un objeto JSON con la clave "occupations": los términos preferentes de ESCO en español de todas las ocupaciones que lo necesitan como esencial, nunca más de {cap}, ordenadas de la ocupación más específica (nivel más profundo de la jerarquía de ESCO y, después, menos requisitos esenciales) a la más general.',
            'Formato de la respuesta:\n- un objeto JSON y ningún otro texto\n- una sola clave, "occupations"\n- su valor: la lista de todas esas ocupaciones ({cap} como máximo), cada una con su término preferente de ESCO en español\n- orden: primero las ocupaciones más específicas (las más profundas en la jerarquía de ESCO y, después, las que tienen menos requisitos esenciales)',
            'Esquema de la respuesta: {"occupations": [cadena, ...]}. Cada cadena es el término preferente de ESCO en español de una ocupación que lo tiene como requisito esencial; inclúyelas todas (no hay más de {cap}), primero las ocupaciones de nivel más detallado en la jerarquía de ESCO y, entre las de igual nivel, las que tienen menos requisitos esenciales. Escribe únicamente el JSON.',
            'Solo JSON: {"occupations": [...]}. Todas las ocupaciones afectadas ({cap} como máximo), con su término preferente de ESCO en español, primero las más específicas.',
            'Es esencial para {cap} ocupaciones de ESCO como máximo: nómbralas todas. Usa sus términos preferentes de ESCO en español, empieza por la ocupación más específica (la más profunda en la jerarquía de ESCO; si dos están al mismo nivel, la que tiene menos requisitos esenciales) y responde únicamente con un objeto JSON cuya única clave sea "occupations".',
        ),
        "pt": (
            'Responde apenas com JSON: {"occupations": [...]}, uma lista de termos preferenciais de profissões da ESCO em português. Inclui todas as profissões para as quais a ESCO o assinala como essencial ({cap} no máximo), primeiro as mais específicas (as de nível mais detalhado na hierarquia da ESCO; em caso de igualdade, as que têm menos requisitos essenciais).',
            'Devolve um objeto JSON com a chave "occupations": os termos preferenciais da ESCO em português de todas as profissões que precisam dele como essencial, nunca mais de {cap}, ordenadas da profissão mais específica (nível mais profundo da hierarquia da ESCO e, depois, menos requisitos essenciais) para a mais geral.',
            'Formato da resposta:\n- um objeto JSON e nenhum outro texto\n- uma única chave, "occupations"\n- o seu valor: a lista de todas essas profissões ({cap} no máximo), cada uma com o seu termo preferencial da ESCO em português\n- ordem: primeiro as profissões mais específicas (as mais profundas na hierarquia da ESCO e, depois, as que têm menos requisitos essenciais)',
            'Esquema da resposta: {"occupations": [string, ...]}. Cada string é o termo preferencial da ESCO em português de uma profissão que o tem como requisito essencial; inclui-as todas (não há mais de {cap}), primeiro as profissões de nível mais detalhado na hierarquia da ESCO e, entre as de igual nível, as que têm menos requisitos essenciais. Escreve apenas o JSON.',
            'Apenas JSON: {"occupations": [...]}. Todas as profissões em causa ({cap} no máximo), com o respetivo termo preferencial da ESCO em português, primeiro as mais específicas.',
            'É essencial para {cap} profissões da ESCO no máximo: indica-as todas. Usa os respetivos termos preferenciais da ESCO em português, começa pela profissão mais específica (a mais profunda na hierarquia da ESCO; se duas estiverem ao mesmo nível, a que tem menos requisitos essenciais) e responde apenas com um objeto JSON cuja única chave seja "occupations".',
        ),
    },
    DESCRIBE: {
        "en": (
            "Answer in English with the description only: a short paragraph (usually one to three sentences) in the style of an ESCO description, with no title, no list and no JSON.",
            "Write plain English prose, usually one to three sentences, as ESCO would describe it. Do not repeat the question or add headings, bullet points or JSON.",
            "Format of the answer:\n- English prose, one paragraph\n- usually one to three sentences, worded like an ESCO description\n- no title, no bullet points, no JSON: nothing but the description",
            "Output: the description and nothing else, as one paragraph of English text of one to three sentences, in the neutral register of the ESCO classification. No JSON, no heading, no list.",
            "One to three sentences of plain English, in ESCO's style. Text only: no JSON, no title, no list.",
            "ESCO describes a concept in a sentence or two of plain prose, sometimes three. Answer in that form, in English, and give only that paragraph: no heading, no list, no JSON.",
        ),
        "es": (
            "Responde en español solo con la descripción: un párrafo breve (normalmente de una a tres frases) al estilo de las descripciones de ESCO, sin título, sin listas y sin JSON.",
            "Escribe texto corrido en español, por lo general de una a tres frases, como lo describiría ESCO. No repitas la pregunta ni añadas encabezados, viñetas o JSON.",
            "Formato de la respuesta:\n- texto en español, un solo párrafo\n- normalmente de una a tres frases, redactadas como una descripción de ESCO\n- sin título, sin viñetas, sin JSON: nada más que la descripción",
            "Salida: la descripción y nada más, en un párrafo de texto en español de entre una y tres frases, con el registro neutro de la clasificación ESCO. Sin JSON, sin encabezado y sin listas.",
            "De una a tres frases en español, al estilo de ESCO. Solo texto: sin JSON, sin título y sin listas.",
            "ESCO describe cada concepto en una o dos frases de texto corrido, a veces tres. Responde de esa forma, en español, y da únicamente ese párrafo: sin encabezado, sin listas y sin JSON.",
        ),
        "pt": (
            "Responde em português apenas com a descrição: um parágrafo breve (normalmente uma a três frases) ao estilo das descrições da ESCO, sem título, sem listas e sem JSON.",
            "Escreve texto corrido em português, em geral uma a três frases, como a ESCO o descreveria. Não repitas a pergunta nem acrescentes títulos, marcadores ou JSON.",
            "Formato da resposta:\n- texto em português, um único parágrafo\n- normalmente uma a três frases, redigidas como uma descrição da ESCO\n- sem título, sem marcadores, sem JSON: nada além da descrição",
            "Saída: a descrição e nada mais, num parágrafo de texto em português com uma a três frases, no registo neutro da classificação ESCO. Sem JSON, sem título e sem listas.",
            "Uma a três frases em português, ao estilo da ESCO. Apenas texto: sem JSON, sem título e sem listas.",
            "A ESCO descreve cada conceito numa ou duas frases de texto corrido, por vezes três. Responde dessa forma, em português, e apresenta apenas esse parágrafo: sem título, sem listas e sem JSON.",
        ),
    },
    FROM_DESCRIPTION: {
        "en": (
            'Where the name of the concept appeared in the text it has been replaced by {mask}. Answer with JSON only, with two keys: "skill" (the ESCO preferred label in English) and "type" ("skill" for a skill or competence, "knowledge" for a knowledge item).',
            'Any occurrence of the concept\'s own name is masked as {mask}. Return one JSON object with two keys: "skill", the ESCO preferred label in English, and "type", which is "skill" for a skill or competence and "knowledge" for a knowledge item.',
            'The concept\'s name, where the text contained it, is shown as {mask}. Reply with a JSON object and nothing else:\n- "skill": the ESCO preferred label of the concept, in English\n- "type": "skill" (a skill or competence) or "knowledge" (a knowledge item)',
            'Answer schema (JSON, no other text): {"skill": "<ESCO preferred label in English>", "type": "skill" | "knowledge"}. In the text, {mask} stands where the name of the concept was removed.',
            'JSON only: {"skill": ..., "type": ...}. "skill" = the ESCO preferred label in English; "type" = "skill" or "knowledge". {mask} hides the concept\'s name.',
            'ESCO sorts its concepts into skills (competences included) and knowledge. Say which concept this is and which of the two groups it belongs to, as one JSON object with nothing around it: "skill" holds the ESCO preferred label in English and "type" holds "skill" or "knowledge". The mark {mask} replaces the concept\'s name wherever the text had it.',
        ),
        "es": (
            'Donde aparecía el nombre del concepto, el texto lo sustituye por {mask}. Responde solo con JSON, con dos claves: "skill" (el término preferente de ESCO en español) y "type" ("skill" si es una capacidad o competencia, "knowledge" si es un conocimiento).',
            'Toda mención del nombre del propio concepto está oculta como {mask}. Devuelve un objeto JSON con dos claves: "skill", el término preferente de ESCO en español, y "type", que vale "skill" para una capacidad o competencia y "knowledge" para un conocimiento.',
            'El nombre del concepto, allí donde el texto lo contenía, aparece como {mask}. Responde con un objeto JSON y nada más:\n- "skill": el término preferente del concepto en ESCO, en español\n- "type": "skill" (una capacidad o competencia) o "knowledge" (un conocimiento)',
            'Esquema de la respuesta (JSON, sin más texto): {"skill": "<término preferente de ESCO en español>", "type": "skill" | "knowledge"}. En el texto, {mask} ocupa el lugar del nombre del concepto, que se ha eliminado.',
            'Solo JSON: {"skill": ..., "type": ...}. "skill" = el término preferente de ESCO en español; "type" = "skill" o "knowledge". {mask} oculta el nombre del concepto.',
            'ESCO divide sus conceptos en capacidades (incluidas las competencias) y conocimientos. Indica de qué concepto se trata y a cuál de los dos grupos pertenece, en un objeto JSON sin nada alrededor: "skill" contiene el término preferente de ESCO en español y "type", "skill" o "knowledge". La marca {mask} sustituye al nombre del concepto allí donde el texto lo incluía.',
        ),
        "pt": (
            'Onde aparecia o nome do conceito, o texto apresenta {mask}. Responde apenas com JSON, com duas chaves: "skill" (o termo preferencial da ESCO em português) e "type" ("skill" se for uma aptidão ou competência, "knowledge" se for um conhecimento).',
            'Qualquer menção ao nome do próprio conceito está ocultada como {mask}. Devolve um objeto JSON com duas chaves: "skill", o termo preferencial da ESCO em português, e "type", que é "skill" para uma aptidão ou competência e "knowledge" para um conhecimento.',
            'O nome do conceito, onde o texto o continha, aparece como {mask}. Responde com um objeto JSON e nada mais:\n- "skill": o termo preferencial do conceito na ESCO, em português\n- "type": "skill" (uma aptidão ou competência) ou "knowledge" (um conhecimento)',
            'Esquema da resposta (JSON, sem mais texto): {"skill": "<termo preferencial da ESCO em português>", "type": "skill" | "knowledge"}. No texto, {mask} ocupa o lugar do nome do conceito, que foi removido.',
            'Apenas JSON: {"skill": ..., "type": ...}. "skill" = o termo preferencial da ESCO em português; "type" = "skill" ou "knowledge". {mask} oculta o nome do conceito.',
            'A ESCO divide os seus conceitos em aptidões (incluindo as competências) e conhecimentos. Indica de que conceito se trata e a qual dos dois grupos pertence, num objeto JSON sem nada à volta: "skill" contém o termo preferencial da ESCO em português e "type", "skill" ou "knowledge". A marca {mask} substitui o nome do conceito onde o texto o incluía.',
        ),
    },
}

# The four lists as noun phrases that fit the BUCKET asks (with the article).
BUCKET_PHRASE = {
    "en": {
        "essential_skills": "the essential skills",
        "essential_knowledge": "the essential knowledge",
        "optional_skills": "the optional skills",
        "optional_knowledge": "the optional knowledge",
    },
    "es": {
        "essential_skills": "las capacidades esenciales",
        "essential_knowledge": "los conocimientos esenciales",
        "optional_skills": "las capacidades optativas",
        "optional_knowledge": "los conocimientos optativos",
    },
    "pt": {
        "essential_skills": "as aptidões essenciais",
        "essential_knowledge": "os conhecimentos essenciais",
        "optional_skills": "as aptidões facultativas",
        "optional_knowledge": "os conhecimentos facultativos",
    },
}

RELATION_NOTE = {
    "en": {
        "essential": "Essential means the occupation normally requires it.",
        "optional": "Optional means it is needed only in some jobs, employers or countries.",
    },
    "es": {
        "essential": "Esencial significa que la ocupación lo requiere normalmente.",
        "optional": "Optativo significa que solo hace falta en algunos puestos, empresas o países.",
    },
    "pt": {
        "essential": "Essencial significa que a profissão normalmente o exige.",
        "optional": "Facultativo significa que só é necessário em alguns postos de trabalho, empregadores ou países.",
    },
}


# ---------------------------------------------------------------- small tools


def clean(text):
    """One line of text without invisible characters or the <i> tags a few Portuguese cells carry."""
    return " ".join(ITALIC.sub("", (text or "").translate(INVISIBLE)).split())


def order(key):
    """A stable pseudo-random sort key for choosing a few of many."""
    return pick(key, 1 << 62)


def fill(template, values):
    return PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)


def prompt(task, lang, seed, **values):
    """An instruction wording and a format wording, both chosen by `seed`."""
    asks, formats = ASKS[task][lang], FORMATS[task][lang]
    ask = asks[pick(f"ask|{task}|{lang}|{seed}", len(asks))]
    fmt = formats[pick(f"format|{task}|{lang}|{seed}", len(formats))]
    return fill(ask, values) + "\n\n" + fill(fmt, values)


def unique(labels):
    """Labels in order, each once (two concepts can share a label in es and pt)."""
    return list(dict.fromkeys(labels))


def note(report, task, lang, reason, n=1):
    report[task][lang][reason] += n


def percentile(ordered, share):
    return ordered[min(len(ordered) - 1, int(len(ordered) * share))]


def stems(text):
    """Crude word stems: the first five letters of every word of four or more."""
    return {w[:5] for w in WORD.findall(text.casefold()) if len(w) >= 4}


def tokens(text):
    """The words and numbers of a text, casefolded."""
    return TOKEN.findall(text.casefold())


def same_word(a, b):
    """Equal up to a plural ending."""
    return a == b or a + "s" == b or b + "s" == a or a + "es" == b or b + "es" == a


def has_phrase(words, phrase):
    """True when the word list `phrase` stands in `words`, plural endings ignored."""
    n = len(phrase)
    return bool(n) and any(
        all(same_word(words[i + k], phrase[k]) for k in range(n)) for i in range(len(words) - n + 1))


# ------------------------------------------------------------- ESCO, prepared


@lru_cache(maxsize=None)
def links():
    """occupation -> {skill: 'essential' | 'optional'}, DigComp heading rows left out."""
    by_occ, _ = esco.relations()
    return {occ: {s: rel for s, rel, kind in rows if kind} for occ, rows in by_occ.items()}


@lru_cache(maxsize=None)
def spread():
    """skill -> number of occupations ESCO links it to (essential or optional)."""
    return Counter(s for linked in links().values() for s in linked)


@lru_cache(maxsize=None)
def linked_occupations():
    """skill -> {'essential': [occupations], 'optional': [occupations]}."""
    out = defaultdict(lambda: {"essential": [], "optional": []})
    for occ, linked in links().items():
        for s, rel in linked.items():
            out[s][rel].append(occ)
    return dict(out)


@lru_cache(maxsize=None)
def skills(lang):
    """skill URI -> Skill for the typed skills (the 5 DigComp headings have no type)."""
    english = esco.skills("en")
    out = {}
    for uri, row in esco.skills(lang).items():
        if row["skillType"]:
            out[uri] = Skill(clean(esco.pref(row)), clean(esco.pref(english[uri])), KIND[row["skillType"]],
                             row["reuseLevel"], row["description"].strip())
    return out


def skill_labels(lang, uri):
    """Every label of a skill, cleaned: the preferred one first, then alternative and hidden ones."""
    row = esco.skills(lang)[uri]
    return unique(clean(text) for text in [esco.pref(row)] + esco.other_labels(row))


@lru_cache(maxsize=None)
def skill_names(lang):
    """casefolded label (preferred, alternative or hidden) -> the skills it names."""
    names = defaultdict(set)
    for uri in esco.skills(lang):
        for text in skill_labels(lang, uri):
            names[text.casefold()].add(uri)
    return dict(names)


def skill_is_unique(lang, uri):
    return len(skill_names(lang)[skills(lang)[uri].label.casefold()]) == 1


def gender_forms(label):
    """['director', 'directora'] for 'director/directora'; [] when not such a pair."""
    parts = [p.strip() for p in label.split("/")]
    if len(parts) != 2 or not all(parts) or parts[0].casefold() == parts[1].casefold():
        return []
    same_shape = len(parts[0].split()) == len(parts[1].split())
    same_stem = parts[0][:3].casefold() == parts[1][:3].casefold()
    return parts if same_shape and same_stem else []


def title_forms(row):
    """Every way this module may write an occupation: the preferred label first."""
    label = clean(esco.pref(row))
    others = [clean(x) for x in esco.other_labels(row) if "/" not in x]
    return unique([label] + gender_forms(label) + others)


def naming_strings(row):
    """Every string that may name an occupation: each label and each side of an 'a/b' label."""
    labels = [esco.pref(row)] + esco.other_labels(row)
    return [clean(part) for label in labels for part in [label] + label.split("/") if clean(part)]


@lru_cache(maxsize=None)
def title_names(lang):
    """casefolded string -> the occupations it may name."""
    names = defaultdict(set)
    for uri, row in esco.occupations(lang).items():
        for text in naming_strings(row):
            names[text.casefold()].add(uri)
    return dict(names)


@lru_cache(maxsize=None)
def titles(lang):
    """occupation -> (preferred label, other usable forms); absent when the
    preferred label also names another occupation."""
    names, out = title_names(lang), {}
    for uri, row in esco.occupations(lang).items():
        label = clean(esco.pref(row))
        forms = [f for f in title_forms(row) if len(names[f.casefold()]) == 1]
        if forms and forms[0] == label:
            out[uri] = (label, [f for f in forms[1:] if f.casefold() != label.casefold()])
    return out


def train_title(lang, occ, key):
    """The title of a train row: the preferred label half the time, else another form."""
    label, others = titles(lang)[occ]
    if not others or pick("form|" + key, 2) == 0:
        return label
    return others[pick("other|" + key, len(others))]


@lru_cache(maxsize=None)
def occupation_label(lang):
    return {uri: clean(esco.pref(row)) for uri, row in esco.occupations(lang).items()}


@lru_cache(maxsize=None)
def lineage():
    """occupation -> itself plus its broader and narrower ESCO occupations."""
    parent = esco.occupation_parent()
    out = {occ: {occ} for occ in esco.occupations("en")}
    for occ in out:
        up = occ
        while up in parent:
            up = parent[up]
            out[occ].add(up)
            out[up].add(occ)
    return out


@lru_cache(maxsize=None)
def skill_neighbours():
    """skill -> skills one step away: broader, narrower or related in ESCO."""
    out = defaultdict(set)
    pairs = [(r["conceptUri"], r["broaderUri"]) for r in esco.read_csv(esco_csv("broaderRelationsSkillPillar", "en"))]
    pairs += [(r["originalSkillUri"], r["relatedSkillUri"]) for r in esco.read_csv(esco_csv("skillSkillRelations", "en"))]
    for a, b in pairs:
        out[a].add(b)
        out[b].add(a)
    return dict(out)


@lru_cache(maxsize=None)
def families():
    """ISCO prefix (sub-major group of 2 digits, minor group of 3) -> its occupations, sorted."""
    out = defaultdict(list)
    for uri, row in sorted(esco.occupations("en").items()):
        out[row["iscoGroup"][:2]].append(uri)
        out[row["iscoGroup"][:3]].append(uri)
    return dict(out)


@lru_cache(maxsize=None)
def family_links(prefix):
    """skill -> how many occupations of an ISCO group ESCO links it to."""
    return Counter(s for occ in families()[prefix] for s in links()[occ])


def is_train_skill(uri):
    return skill_split()[uri] == TRAIN


def is_train_occupation(uri):
    return occ_split(uri) == TRAIN


def kept_share(true, keep):
    """Share of a true list that a train answer may still name."""
    return sum(1 for x in true if keep(x)) / len(true) if true else 1.0


# ----------------------------------------------------------- role requirements


def distinctive(skill):
    return (spread()[skill], skills("en")[skill].english.casefold(), skill)


@lru_cache(maxsize=None)
def requirement_lists(occ):
    """bucket key -> every skill of that bucket, most distinctive first (uncapped)."""
    english = skills("en")
    out = {key: [] for key in BUCKET_CAP}
    for skill, relation in links()[occ].items():
        kind = "skills" if english[skill].kind == "skill" else "knowledge"
        out[f"{relation}_{kind}"].append(skill)
    return {key: sorted(found, key=distinctive) for key, found in out.items()}


def settle_requirements(occ, keys):
    """(lists to show, is_train) for the buckets `keys` of one occupation.

    A train occupation shows its lists without held-out skills, unless that
    would keep fewer than MIN_KEPT of some true capped list: then the lists
    are the true ones and the item is not a train item.
    """
    full = requirement_lists(occ)
    true = {key: full[key][:BUCKET_CAP[key]] for key in keys}
    if not is_train_occupation(occ):
        return true, False
    if any(kept_share(true[key], is_train_skill) < MIN_KEPT for key in keys):
        return true, False
    return {key: [s for s in full[key] if is_train_skill(s)][:BUCKET_CAP[key]] for key in keys}, True


def whole_lists(lang, occ, keys):
    """For a scorer: the uncapped lists of an occupation and their held-out members."""
    labels, full = skills(lang), requirement_lists(occ)
    return {
        "full": {key: unique(labels[s].label for s in full[key]) for key in keys},
        "held_out": {key: unique(labels[s].label for s in full[key] if not is_train_skill(s)) for key in keys},
    }


def requirement_item(task, lang, occ, title, shown, values):
    labels = skills(lang)
    answer = {key: unique(labels[s].label for s in found) for key, found in shown.items()}
    listed = [s for found in shown.values() for s in found]
    seed = "|".join([occ, title] + list(shown))
    user = prompt(task, lang, seed, title=title, **values)
    row = example(task, lang, item_split([occ], listed), user, answer, [occ] + listed, SOURCE)
    scoring = whole_lists(lang, occ, list(shown)) if row["split"] != TRAIN else None
    return Item((lang, title.casefold()) + tuple(shown), row, scoring)


def role_items(lang, report):
    """role-requirements: all four lists, one row per occupation."""
    values = {"skills": SKILL_CAP, "knowledge": KNOWLEDGE_CAP}
    items = []
    for occ in sorted(esco.occupations(lang)):
        if occ not in titles(lang):
            note(report, ROLE, lang, "dropped_title_names_several_occupations")
            continue
        shown, train = settle_requirements(occ, list(BUCKET_CAP))
        if is_train_occupation(occ) and not train:
            note(report, ROLE, lang, "dropped_train_occupation_with_a_list_mostly_held_out")
            continue
        title = train_title(lang, occ, occ) if train else titles(lang)[occ][0]
        items.append(requirement_item(ROLE, lang, occ, title, shown, values))
    return items


def bucket_items(lang, report):
    """role-requirements-bucket: one non-empty list per item."""
    items = []
    for occ in sorted(esco.occupations(lang)):
        if occ not in titles(lang):
            note(report, BUCKET, lang, "dropped_title_names_several_occupations")
            continue
        for key, relation, cap in BUCKETS:
            if not requirement_lists(occ)[key]:
                note(report, BUCKET, lang, "skipped_empty_bucket")
                continue
            shown, train = settle_requirements(occ, [key])
            if is_train_occupation(occ) and not train:
                note(report, BUCKET, lang, "train_occupation_list_left_as_eval_mostly_held_out")
            title = train_title(lang, occ, occ + "|" + key) if train else titles(lang)[occ][0]
            values = {"bucket": BUCKET_PHRASE[lang][key], "key": key, "cap": cap,
                      "note": RELATION_NOTE[lang][relation]}
            items.append(requirement_item(BUCKET, lang, occ, title, shown, values))
    return items


def list_length_report():
    """How long the four lists are before capping, over all occupations."""
    out = {}
    for key, _, cap in BUCKETS:
        sizes = sorted(len(requirement_lists(occ)[key]) for occ in links())
        out[key] = {
            "cap": cap, "occupations": len(sizes), "empty": sizes.count(0), "min": sizes[0],
            "p25": percentile(sizes, 0.25), "median": percentile(sizes, 0.5), "p75": percentile(sizes, 0.75),
            "p90": percentile(sizes, 0.9), "max": sizes[-1], "longer_than_cap": sum(1 for n in sizes if n > cap),
        }
    return out


# -------------------------------------------------------------- skill relevance


def breadth(skill):
    """The band of a skill by the occupations ESCO links it to: 0 (the narrowest)
    to len(BREADTH_BANDS) - 1, or None when it is wider than the widest band."""
    linked = spread()[skill]
    return next((band for band, top in enumerate(BREADTH_BANDS) if linked <= top), None)


def breadth_name(band):
    """'1-3', '4-10', ...: the occupations a skill of this band is linked to."""
    return f"{BREADTH_BANDS[band - 1] + 1 if band else 1}-{BREADTH_BANDS[band]}"


def linked_to_lineage(occ):
    """Skills linked to the occupation or to its broader and narrower occupations."""
    return {s for relative in lineage()[occ] for s in links()[relative]}


@lru_cache(maxsize=None)
def sibling_specialities(minor):
    """Skills of the narrower bands that one occupation of an ISCO minor group needs
    as essential and that no other occupation of its sub-major group is linked to."""
    linked = family_links(minor[:2])
    return frozenset(s for occ in families()[minor] for s, relation in links()[occ].items()
                     if relation == "essential" and linked[s] == 1 and breadth(s) in SIBLING_BANDS)


@lru_cache(maxsize=None)
def foreign_skills(submajor):
    """Skills of the wider bands that no occupation of an ISCO sub-major group is
    linked to, although ESCO's average rate would give it MIN_EXPECTED_LINKS."""
    linked, size, everyone = family_links(submajor), len(families()[submajor]), len(links())
    return frozenset(s for s, n in spread().items()
                     if breadth(s) in FOREIGN_BANDS and not linked[s] and size * n / everyone >= MIN_EXPECTED_LINKS)


@lru_cache(maxsize=None)
def unrelated_pools(occ):
    """breadth band -> the skills safe to call unrelated to `occ`, in a stable order.

    Safe: a sibling's speciality or a skill foreign to the whole sub-major
    group, not linked to the occupation's lineage nor one step from a skill
    that is.
    """
    group = esco.occupations("en")[occ]["iscoGroup"]
    linked = linked_to_lineage(occ)
    blocked = linked | {n for s in linked for n in skill_neighbours().get(s, ())}
    pools = defaultdict(list)
    for skill in sorted((sibling_specialities(group[:3]) | foreign_skills(group[:2])) - blocked,
                        key=lambda s: order(occ + "|" + s)):
        pools[breadth(skill)].append(skill)
    return dict(pools)


def mirrored_unrelated(lang, occ, positives, quota):
    """Up to `quota` safe negatives, each from the breadth band of one of the
    occupation's positives (or, when that band has none left, the nearest)."""
    pools = {band: [s for s in found if skill_is_unique(lang, s)] for band, found in unrelated_pools(occ).items()}
    wanted = [breadth(s) for s in sorted(positives, key=lambda s: order("mirror|" + occ + "|" + s))[:quota]]
    out = []
    for band in wanted:
        nearest = min((b for b in pools if pools[b]), key=lambda b: (abs(b - band), b), default=None)
        if nearest is not None:
            out.append(pools[nearest].pop(0))
    return out


def linked_skills(lang, occ, relation):
    """The skills ESCO links to an occupation with `relation`, usable here, in a stable order."""
    found = [s for s, rel in links()[occ].items()
             if rel == relation and breadth(s) is not None and skill_is_unique(lang, s)]
    return sorted(found, key=lambda s: order(occ + "|" + s))


def relevance_item(lang, occ, skill, relation):
    split = item_split([occ], [skill])
    pair = occ + "|" + skill
    title = train_title(lang, occ, pair) if split == TRAIN else titles(lang)[occ][0]
    label = skills(lang)[skill].label
    user = prompt(RELEVANCE, lang, pair, title=title, skill=label)
    row = example(RELEVANCE, lang, split, user, {"relation": relation}, [occ, skill], SOURCE)
    return Item((lang, title.casefold(), label.casefold()), row, {"breadth": breadth_name(breadth(skill))})


def relevance_items(lang, report):
    """skill-relevance: per occupation, a fixed quota of each of the three classes."""
    items = []
    for occ in sorted(esco.occupations(lang)):
        if occ not in titles(lang):
            note(report, RELEVANCE, lang, "dropped_title_names_several_occupations")
            continue
        chosen = {relation: linked_skills(lang, occ, relation)[:RELEVANCE_QUOTA[relation]]
                  for relation in ("essential", "optional")}
        positives = chosen["essential"] + chosen["optional"]
        chosen["unrelated"] = mirrored_unrelated(lang, occ, positives, RELEVANCE_QUOTA["unrelated"])
        for relation, quota in RELEVANCE_QUOTA.items():
            if len(chosen[relation]) < quota:
                note(report, RELEVANCE, lang, f"occupations_short_of_{relation}")
            items += [relevance_item(lang, occ, s, relation) for s in chosen[relation]]
    return items


def class_report(items):
    """skill-relevance: rows per language, split and class, after every filter."""
    counts = {lang: {split: Counter() for split in SPLITS} for lang in LANGS}
    for item in items:
        row = item.row
        counts[row["lang"]][row["split"]][row["answer"]["relation"]] += 1
    return {lang: {split: dict(sorted(c.items())) for split, c in by_split.items()} for lang, by_split in counts.items()}


def breadth_report(items):
    """skill-relevance: rows per split, breadth band of the skill and class, all languages."""
    bands = [breadth_name(band) for band in range(len(BREADTH_BANDS))]
    counts = {split: {band: Counter() for band in bands} for split in SPLITS}
    for item in items:
        counts[item.row["split"]][item.scoring["breadth"]][item.row["answer"]["relation"]] += 1
    return {split: {band: dict(sorted(c.items())) for band, c in by_band.items()} for split, by_band in counts.items()}


# ---------------------------------------------------------------- skill tasks


def only_inflects(phrase, label):
    """True when a phrase has the word stems of the label and no other."""
    return stems(phrase) == stems(label)


def raw_phrases(lang, uri, report):
    """Alternative and hidden labels that name this skill and no other, at most
    NORMALISE_PER_SKILL; two in three of those that only inflect the label rank last."""
    label, names, cap = skills(lang)[uri].label, skill_names(lang), NORMALISE_PER_SKILL[lang]
    found = [p for p in skill_labels(lang, uri) if p.casefold() != label.casefold()]
    usable = [p for p in found if len(names[p.casefold()]) == 1]
    late = {p for p in usable if only_inflects(p, label) and pick("inflection|" + uri + "|" + p, SAME_STEMS_ONE_IN)}
    note(report, NORMALISE, lang, "candidate_pairs", len(found))
    note(report, NORMALISE, lang, "dropped_phrase_names_several_skills", len(found) - len(usable))
    note(report, NORMALISE, lang, "dropped_over_per_skill_cap", max(0, len(usable) - cap))
    return sorted(usable, key=lambda p: (p in late, order(uri + "|" + p)))[:cap]


def normalise_items(lang, report):
    """skill-normalise: a raw phrase -> the ESCO skill, its type and reuse level."""
    items = []
    for uri, skill in sorted(skills(lang).items()):
        answer = {"skill": skill.label, "english": skill.english, "type": skill.kind, "reuse": skill.reuse}
        for phrase in raw_phrases(lang, uri, report):
            if only_inflects(phrase, skill.label):
                note(report, NORMALISE, lang, "kept_phrase_only_inflects_the_label")
            user = prompt(NORMALISE, lang, uri + "|" + phrase, phrase=phrase)
            row = example(NORMALISE, lang, item_split((), [uri]), user, answer, [uri], SOURCE)
            items.append(Item((lang, phrase.casefold()), row))
    return items


def specific(occ):
    """Sort key: deepest ESCO level first, then fewest essential links."""
    row = esco.occupations("en")[occ]
    essential = sum(1 for rel in links()[occ].values() if rel == "essential")
    return (-row["code"].count("."), essential, clean(esco.pref(row)).casefold(), occ)


def settle_occupations(skill):
    """(occupations the skill is essential to, most specific first; why the item is not built, or None).

    Built: a specific skill essential to MIN_OCCUPATIONS to OCCUPATION_CAP
    occupations. A train skill needs all of them to be train occupations; with
    under MIN_KEPT of them it is an eval item, in between it would be a train
    answer shorter than the truth and is dropped.
    """
    found = sorted(linked_occupations().get(skill, {}).get("essential", ()), key=specific)
    if skills("en")[skill].reuse not in SPECIFIC_REUSE:
        return found, "skipped_reuse_level_not_sector_or_occupation_specific"
    if not MIN_OCCUPATIONS <= len(found) <= OCCUPATION_CAP:
        return found, f"skipped_not_essential_to_{MIN_OCCUPATIONS}_to_{OCCUPATION_CAP}_occupations"
    if is_train_skill(skill) and MIN_KEPT <= kept_share(found, is_train_occupation) < 1:
        return found, "dropped_train_skill_with_some_occupations_held_out"
    return found, None


def occupations_item(lang, uri, shown):
    skill, label = skills(lang)[uri], occupation_label(lang)
    answer = {"occupations": unique(label[o] for o in shown)}
    user = prompt(OCCUPATIONS, lang, uri, skill=skill.label, cap=OCCUPATION_CAP)
    row = example(OCCUPATIONS, lang, item_split(shown, [uri]), user, answer, shown + [uri], SOURCE)
    optional = sorted(linked_occupations()[uri]["optional"], key=specific)
    scoring = {"optional": unique(label[o] for o in optional),
               "held_out": unique(label[o] for o in shown if not is_train_occupation(o))}
    return Item((lang, skill.label.casefold()), row, scoring)


def occupations_items(lang, report):
    """skill-occupations: a skill -> all the occupations that need it as essential."""
    items = []
    for uri in sorted(skills(lang)):
        shown, why_not = settle_occupations(uri)
        if why_not is None and not skill_is_unique(lang, uri):
            why_not = "dropped_label_names_several_skills"
        if why_not:
            note(report, OCCUPATIONS, lang, why_not)
        else:
            items.append(occupations_item(lang, uri, shown))
    return items


def prose(description):
    """A description fit to copy as one paragraph, or None (a list, or stray markup or backslashes)."""
    if "\n" in description:
        return None
    text = clean(description)
    return None if re.search(r"[<>\\]", text) else text


def describe_items(lang, report):
    """skill-describe: a skill -> its ESCO description, as prose."""
    items = []
    for uri, skill in sorted(skills(lang).items()):
        text = prose(skill.description)
        if text is None:
            note(report, DESCRIBE, lang, "dropped_description_is_a_list_or_has_markup")
            continue
        if not skill_is_unique(lang, uri):
            note(report, DESCRIBE, lang, "dropped_label_names_several_skills")
            continue
        if text != " ".join(skill.description.split()):
            note(report, DESCRIBE, lang, "italic_tags_or_invisible_characters_removed")
        user = prompt(DESCRIBE, lang, uri, skill=skill.label)
        row = example(DESCRIBE, lang, item_split((), [uri]), user, text, [uri], SOURCE, assistant=text)
        items.append(Item((lang, skill.label.casefold()), row))
    return items


def mask_label(text, label):
    """`text` with every whole-word mention of the label masked, or None when
    the label survives as the start of a longer word (an inflection)."""
    bounded = re.compile(r"(?<!\w)" + re.escape(label) + r"(?!\w)", re.IGNORECASE)
    masked = bounded.sub(MASK, text)
    return None if re.search(r"(?<!\w)" + re.escape(label), masked, re.IGNORECASE) else masked


def words_left(masked):
    """How many words stand around the mask."""
    return sum(1 for w in masked.split() if MASK not in w)


def names_itself(lang, uri, masked):
    """True when a label of the skill (preferred, alternative or hidden) is still
    written in the masked text, plural endings, hyphens and capitals ignored."""
    words = tokens(masked)
    return any(has_phrase(words, tokens(label)) for label in skill_labels(lang, uri))


def why_unusable(lang, uri, masked):
    """The reason a masked description is no item, or None."""
    if masked is None:
        return "dropped_label_survives_masking_as_inflection"
    if words_left(masked) < MIN_DESCRIPTION_WORDS:
        return "dropped_too_few_words_left"
    if names_itself(lang, uri, masked):
        return "dropped_a_label_of_the_skill_left_in_text"
    if masked.startswith(MASK) and words_left(masked) < MIN_WORDS_AFTER_OPENING_MASK:
        return "dropped_opens_with_mask_and_little_follows"
    return None


def masked_descriptions(lang, report):
    """skill URI -> masked description, for the descriptions that mask cleanly."""
    out = {}
    for uri, skill in sorted(skills(lang).items()):
        text = prose(skill.description)
        if text is None:
            note(report, FROM_DESCRIPTION, lang, "dropped_description_is_a_list_or_has_markup")
            continue
        masked = mask_label(text, skill.label)
        why_not = why_unusable(lang, uri, masked)
        if why_not:
            note(report, FROM_DESCRIPTION, lang, why_not)
        else:
            note(report, FROM_DESCRIPTION, lang, "label_masked" if masked != text else "label_absent_from_text")
            out[uri] = masked
    return out


def label_words_left(label, masked):
    """'none', 'some' or 'all': how many word stems of the label the masked text still has."""
    wanted = stems(label)
    left = len(wanted & stems(masked))
    return "none" if not left else "all" if left == len(wanted) else "some"


def from_description_items(lang, report):
    """skill-from-description: a masked description -> the skill and its type."""
    masked = masked_descriptions(lang, report)
    seen = Counter(text.casefold() for text in masked.values())
    items = []
    for uri, text in masked.items():
        if seen[text.casefold()] > 1:
            note(report, FROM_DESCRIPTION, lang, "dropped_description_shared_by_several_skills")
            continue
        skill = skills(lang)[uri]
        user = prompt(FROM_DESCRIPTION, lang, uri, description=text, mask=MASK)
        answer = {"skill": skill.label, "type": skill.kind}
        row = example(FROM_DESCRIPTION, lang, item_split((), [uri]), user, answer, [uri], SOURCE)
        items.append(Item((lang, text.casefold()), row, {"label_words_left": label_words_left(skill.label, text)}))
    return items


def label_words_report(items):
    """skill-from-description: rows per split by the label words the text keeps, all languages."""
    counts = {split: Counter() for split in SPLITS}
    for item in items:
        counts[item.row["split"]][item.scoring["label_words_left"]] += 1
    return {split: dict(sorted(c.items())) for split, c in counts.items()}


# ------------------------------------------------------------------- assembly

BUILDERS = {
    ROLE: role_items,
    BUCKET: bucket_items,
    RELEVANCE: relevance_items,
    NORMALISE: normalise_items,
    OCCUPATIONS: occupations_items,
    DESCRIBE: describe_items,
    FROM_DESCRIPTION: from_description_items,
}


def without_train_overlap(items, report, task, lang):
    """Drop every train item whose input is also the input of an eval item."""
    held = {item.key for item in items if item.row["split"] != TRAIN}
    kept = [item for item in items if item.row["split"] != TRAIN or item.key not in held]
    note(report, task, lang, "dropped_train_input_equals_eval_input", len(items) - len(kept))
    return kept


def source_report():
    """What the DigComp exclusion removed, and how long the lists are."""
    by_occ, _ = esco.relations()
    untyped = [rel for rows in by_occ.values() for _, rel, kind in rows if not kind]
    return {
        "digcomp_heading_skills_excluded": len(esco.skills("en")) - len(skills("en")),
        "digcomp_heading_relation_rows_excluded": dict(sorted(Counter(untyped).items())),
        "requirement_list_lengths_before_capping": list_length_report(),
    }


def build_items():
    """({task: [Item]}, report) for every task and language, in a fixed order."""
    report = {task: {lang: Counter() for lang in LANGS} for task in TASKS}
    items = {task: [] for task in TASKS}
    for task in TASKS:
        for lang in LANGS:
            found = without_train_overlap(BUILDERS[task](lang, report), report, task, lang)
            for item in found:
                note(report, task, lang, "rows_" + item.row["split"])
            items[task] += found
    counts = {task: {lang: dict(sorted(c.items())) for lang, c in by_lang.items()} for task, by_lang in report.items()}
    return items, {
        "source": source_report(),
        "skill_relevance_classes": class_report(items[RELEVANCE]),
        "skill_relevance_classes_by_breadth": breadth_report(items[RELEVANCE]),
        "skill_from_description_label_words_left": label_words_report(items[FROM_DESCRIPTION]),
        "tasks": counts,
    }


def scoring_rows(items):
    """One record per eval row that a scorer needs more than `answer` for."""
    for found in items.values():
        for item in found:
            row = item.row
            if item.scoring and row["split"] != TRAIN:
                yield dict({"id": row["id"], "task": row["task"], "lang": row["lang"], "split": row["split"]},
                           **item.scoring)


def write_reports(items, report):
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(SCORING_PATH, "w", encoding="utf-8") as f:
        for record in scoring_rows(items):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_table(table):
    print(f"{'task':28}{'split':8}" + "".join(f"{lang:>9}" for lang in LANGS))
    for task, stats in table.items():
        for split in SPLITS:
            print(f"{task:28}{split:8}" + "".join(f"{stats[split].get(lang, 0):>9}" for lang in LANGS))


def main():
    """Write every task and the two reports; print and return the count table."""
    items, report = build_items()
    table = {task: write_task(task, [item.row for item in found]) for task, found in items.items()}
    write_reports(items, report)
    print_table(table)
    return table


if __name__ == "__main__":
    import argparse
    # no options: --help and a mistyped argument stop here, before anything is read or written
    argparse.ArgumentParser(prog="python3 -m gold.requirements", description=(__doc__ or "").strip().splitlines()[0]).parse_args()
    main()
