"""Gold tasks about occupation titles and hierarchy, built from ESCO v1.2.1 only.

Reads the ESCO occupations, ISCO-08 groups and broader relations in English,
Spanish and Portuguese (through lib.esco) and writes, under out/gold/<task>/,
the train / eval_a / eval_b rows of seven tasks:

  title-normalise         raw title -> ESCO occupation, English label, ISCO-08 unit group
  title-candidates        a title shared by several occupations -> all of them
  title-pivot             es or pt title -> English label; en title -> es and pt labels
  title-from-description  ESCO description with the occupation's name masked -> occupation
  describe-occupation     title -> the ESCO description, as prose
  occupation-hierarchy    title -> broader ESCO occupation and the ISCO-08 path
  title-siblings          raw title + lettered sibling occupations -> the right letter or "none"

Rules that shape the rows:

  * A title that says too little to mean one occupation ("driver", "technician")
    is no single-answer input, even when ESCO lists it under one occupation only.
  * A train row is dropped when its input is an eval input of the task, or names
    a held-out occupation in another language.
  * Labels stay as ESCO publishes them. The few malformed 'masculine/feminine'
    labels are listed in the report and are never the target of an eval row.
  * In English items "english" repeats "occupation" (one answer shape for the
    three languages); the prompts say so.
  * describe-occupation is a prose task: its answer is the text itself, the
    same string as the assistant message (as in skill-describe and
    us-describe-occupation).

It also writes out/gold/occupations-report.json: the counts, what each quality
rule left out, the difficulty bands of the items (near copies of the label,
items a word-overlap rule solves) and the malformed labels. Every choice is a
hash of the item (lib.split.pick), so two runs give the same bytes.
"""
import json
import re
import unicodedata
from collections import Counter, defaultdict, namedtuple
from fractions import Fraction
from functools import lru_cache

from lib import esco
from lib.io import example, write_task
from lib.paths import LANGS, OUT
from lib.split import SPLITS, TRAIN, item_split, occ_split, pick

SOURCE = "esco-1.2.1"
TASKS = (
    "title-normalise",
    "title-candidates",
    "title-pivot",
    "title-from-description",
    "describe-occupation",
    "occupation-hierarchy",
    "title-siblings",
)

TRIVIAL_TRAIN_SHARE = Fraction(20, 100)  # trivial variants of the preferred label: at most this share of a task's train rows
CLOSE_TRAIN_SHARE = Fraction(30, 100)  # trivial variants and near copies together: at most this share of a task's train rows
NEAR_COPY_OVERLAP = Fraction(1, 2)  # a title is a near copy of the preferred label from this share of common long words
GENERIC_MIN_OTHERS = 3  # a title whose words all stand in a label of this many other occupations is generic
MAX_CANDIDATE_OCCUPATIONS = 6  # a title shared by more occupations than this says too little to list them
PIVOT_EN_ALTERNATIVES = 3  # English alternative labels per occupation in title-pivot, beside the preferred one
PIVOT_EVAL_SLASH_PERCENT = 30  # held-out 'masculine/feminine' labels given whole in title-pivot; the rest give one form
SIBLING_TITLES = 3  # raw titles per occupation and language in title-siblings
SIBLING_NONE_PERCENT = 15  # share of title-siblings items built with the right occupation left out
SIBLING_HELD_OUT_FIRST = 2  # wrong options that are held out too, when the target is and its group has them
SIBLING_EASY_SHARE = Fraction(25, 100)  # items a word-overlap rule answers right: at most this share per language and split
SIBLING_TRAIN_ROWS = 1500  # title-siblings train rows per language
LONG_WORD = 4  # words shorter than this ("de", "of", "and") do not count as shared words
MAX_SENTENCES = 4  # describe-occupation asks for at most this many sentences

# Difficulty bands of an item. A trivial variant is the preferred label up to
# case, accents, hyphens, plural or gender form; a near copy differs from it by
# about one word (is_near_copy); an easy item is one the word-overlap rule of
# title-siblings answers right (overlap_choice).
PLAIN, NEAR, TRIVIAL, EASY = "plain", "near copy", "trivial variant", "word overlap right"

# One item before it is written: `key` is its input string (casefolded), which
# the shared-input and eval/train overlap rules compare.
Item = namedtuple("Item", "lang key band row")

# ---------------------------------------------------------------------------
# Prompt templates. Six per task and language, written in the language of the
# item; every one states the task and the exact output format, because the
# unmodified base model is scored on the same eval items. JSON keys stay English.
# ---------------------------------------------------------------------------

NORMALISE_TEMPLATES = {
    "en": (
        'Normalise this raw job title to its ESCO occupation.\nJob title: "{title}"\nReply with one JSON object and nothing else. Keys: "occupation" (the ESCO preferred label of the occupation, as ESCO writes it), "english" (that same label once more: the title is in English, so the two values are identical), "isco" (the 4-digit ISCO-08 unit group code, as a string) and "isco_title" (the English name of that ISCO-08 unit group).',
        'Which ESCO occupation does the job title "{title}" belong to? Answer only with JSON in this shape: {"occupation": "<ESCO preferred label>", "english": "<the same label, repeated>", "isco": "<4-digit ISCO-08 unit group code>", "isco_title": "<name of that unit group in English>"}. The title is in English, so "english" simply repeats "occupation".',
        'A CV lists the job title "{title}". Map it to the ESCO classification. Output a single JSON object, no extra text, with four string fields: "occupation" = the ESCO preferred label in the language of the title; "english" = the ESCO preferred label in English, which for this English title is the same string as "occupation"; "isco" = the four digits of the ISCO-08 unit group; "isco_title" = the title of that unit group in English.',
        'Raw title: {title}\n\nTask: find the ESCO occupation this title is a label of, and its ISCO-08 unit group. Return JSON only, with the keys "occupation" (the preferred label ESCO gives the occupation), "english" (the same label again, since the title is already in English), "isco" (4-digit ISCO-08 code, a string) and "isco_title" (English label of the ISCO-08 unit group).',
        'Standardise the job title below against ESCO and ISCO-08.\n\n"{title}"\n\nGive your answer as a JSON object, with nothing before or after it:\n- "occupation": preferred ESCO occupation label\n- "english": the same label a second time (for an English title the two fields are equal)\n- "isco": ISCO-08 unit group code (a string of 4 digits)\n- "isco_title": ISCO-08 unit group name, in English',
        'You are cleaning job titles for a jobs database. For the title "{title}", give the canonical ESCO occupation. Respond with JSON and no commentary: {"occupation": ESCO preferred label (spelled as in ESCO), "english": that label repeated unchanged (the title is English), "isco": ISCO-08 unit group code as a 4-character string, "isco_title": name of that ISCO-08 unit group in English}.',
    ),
    "es": (
        'Normaliza este título de puesto a su ocupación de ESCO.\nTítulo: "{title}"\nResponde solo con un objeto JSON con estas claves: "occupation" (el término preferente de la ocupación en ESCO, en español, tal como lo escribe ESCO, con las formas masculina y femenina separadas por una barra cuando ESCO da las dos), "english" (el término preferente de ESCO en inglés), "isco" (el código de cuatro dígitos del grupo primario de la CIUO-08, como cadena) e "isco_title" (el nombre de ese grupo primario en español).',
        '¿A qué ocupación de ESCO corresponde el título de puesto «{title}»? Contesta únicamente con JSON de esta forma: {"occupation": "<término preferente de ESCO en español; si ESCO da los dos géneros, «masculino/femenino»>", "english": "<término preferente de ESCO en inglés>", "isco": "<código de 4 dígitos del grupo primario de la CIUO-08 (ISCO-08)>", "isco_title": "<nombre de ese grupo primario en español>"}.',
        'En un currículum aparece el puesto "{title}". Clasifícalo según ESCO. Devuelve un único objeto JSON, sin texto adicional, con cuatro campos de texto: "occupation" = el término preferente de la ocupación en ESCO, en español y escrito como en ESCO (forma masculina y femenina separadas por «/» cuando existan las dos); "english" = el término preferente de ESCO en inglés; "isco" = los cuatro dígitos del grupo primario de la CIUO-08 (ISCO-08); "isco_title" = el título de ese grupo primario en español.',
        'Título sin normalizar: {title}\n\nTarea: identifica la ocupación de ESCO a la que pertenece este título y su grupo primario de la CIUO-08. Devuelve solo JSON con las claves "occupation" (término preferente de ESCO en español; si ESCO da masculino y femenino, las dos formas separadas por una barra), "english" (término preferente de ESCO en inglés), "isco" (código CIUO-08 de 4 dígitos, como cadena) e "isco_title" (nombre del grupo primario en español).',
        'Estandariza el siguiente título de puesto con ESCO y la CIUO-08 (ISCO-08).\n\n"{title}"\n\nDa la respuesta como un objeto JSON, sin nada antes ni después:\n- "occupation": término preferente de la ocupación en ESCO, en español (con «masculino/femenino» cuando ESCO da las dos formas)\n- "english": término preferente de la ocupación en ESCO, en inglés\n- "isco": código del grupo primario de la CIUO-08 (cadena de 4 dígitos)\n- "isco_title": nombre del grupo primario de la CIUO-08, en español',
        'Estás depurando los títulos de puesto de una base de datos de empleo. Para el título "{title}", indica la ocupación canónica de ESCO. Responde con JSON y sin comentarios: {"occupation": término preferente de ESCO en español, escrito como en ESCO (las dos formas de género separadas por «/» si ESCO las da), "english": término preferente de ESCO en inglés, "isco": código del grupo primario de la CIUO-08 como cadena de 4 caracteres, "isco_title": nombre de ese grupo primario en español}.',
    ),
    "pt": (
        'Normaliza este título profissional para a respetiva profissão da ESCO.\nTítulo: "{title}"\nResponde apenas com um objeto JSON com estas chaves: "occupation" (o termo preferencial da profissão na ESCO, em português, tal como a ESCO o escreve, com as formas masculina e feminina separadas por uma barra quando a ESCO dá as duas), "english" (o termo preferencial da ESCO em inglês), "isco" (o código de quatro dígitos do grupo base da CITP-08, como string) e "isco_title" (o nome desse grupo base em português).',
        'A que profissão da ESCO corresponde o título profissional «{title}»? Responde unicamente com JSON com esta forma: {"occupation": "<termo preferencial da ESCO em português; se a ESCO der os dois géneros, «masculino/feminino»>", "english": "<termo preferencial da ESCO em inglês>", "isco": "<código de 4 dígitos do grupo base da CITP-08 (ISCO-08)>", "isco_title": "<nome desse grupo base em português>"}.',
        'Num currículo aparece o cargo "{title}". Classifica-o segundo a ESCO. Devolve um único objeto JSON, sem texto adicional, com quatro campos de texto: "occupation" = o termo preferencial da profissão na ESCO, em português e escrito como na ESCO (forma masculina e feminina separadas por «/» quando existem as duas); "english" = o termo preferencial da ESCO em inglês; "isco" = os quatro dígitos do grupo base da CITP-08 (ISCO-08); "isco_title" = o título desse grupo base em português.',
        'Título por normalizar: {title}\n\nTarefa: identifica a profissão da ESCO a que este título pertence e o respetivo grupo base da CITP-08. Devolve apenas JSON com as chaves "occupation" (termo preferencial da ESCO em português; se a ESCO der masculino e feminino, as duas formas separadas por uma barra), "english" (termo preferencial da ESCO em inglês), "isco" (código CITP-08 de 4 dígitos, como string) e "isco_title" (nome do grupo base em português).',
        'Uniformiza o seguinte título profissional de acordo com a ESCO e a CITP-08 (ISCO-08).\n\n"{title}"\n\nDá a resposta como um objeto JSON, sem nada antes nem depois:\n- "occupation": termo preferencial da profissão na ESCO, em português (com «masculino/feminino» quando a ESCO dá as duas formas)\n- "english": termo preferencial da profissão na ESCO, em inglês\n- "isco": código do grupo base da CITP-08 (string de 4 dígitos)\n- "isco_title": nome do grupo base da CITP-08, em português',
        'Estás a limpar os títulos profissionais de uma base de dados de emprego. Para o título "{title}", indica a profissão canónica da ESCO. Responde com JSON e sem comentários: {"occupation": termo preferencial da ESCO em português, escrito como na ESCO (as duas formas de género separadas por «/» se a ESCO as der), "english": termo preferencial da ESCO em inglês, "isco": código do grupo base da CITP-08 como string de 4 caracteres, "isco_title": nome desse grupo base em português}.',
    ),
}

CANDIDATES_TEMPLATES = {
    "en": (
        'The job title "{title}" is a label of more than one ESCO occupation. List every ESCO occupation that carries it.\nReply with JSON only: {"occupations": [...]}, where each item is an object with "occupation" (the ESCO preferred label), "english" (that same label once more: the title is in English, so the two values are identical) and "isco" (the 4-digit ISCO-08 unit group code, as a string). Sort the items alphabetically by "english".',
        'Job title: {title}\n\nThis title is ambiguous in ESCO: several occupations have it as a preferred or alternative label. Return all of them as JSON and nothing else, in the form {"occupations": [{"occupation": "<ESCO preferred label>", "english": "<the same label, repeated>", "isco": "<4-digit ISCO-08 unit group code>"}]}, ordered alphabetically by the "english" value. The title is in English, so "english" simply repeats "occupation".',
        'Which ESCO occupations could the title "{title}" refer to? It names more than one. Answer with a single JSON object whose only key, "occupations", holds a list sorted by English label; every entry has three string fields: "occupation" (preferred ESCO label in the language of the title), "english" (preferred ESCO label in English, which for this English title is the same string as "occupation") and "isco" (ISCO-08 unit group code, 4 digits).',
        'In ESCO the title "{title}" does not point to a single occupation. Give every occupation it is a label of.\nOutput format, JSON only: an object with the key "occupations", a list in alphabetical order of "english". Each element: {"occupation": ESCO preferred label, "english": the same label again (the title is already in English), "isco": ISCO-08 unit group code as a string of 4 digits}.',
        'A recruiter typed "{title}". ESCO uses that title for several distinct occupations. List the candidates.\nRespond with JSON, no commentary: {"occupations": [...]}. For each candidate give "occupation" (its ESCO preferred label), "english" (that label repeated unchanged, because the title is English) and "isco" (its 4-digit ISCO-08 unit group code, a string). Order the list alphabetically by "english".',
        'Disambiguate the job title below by listing all the ESCO occupations that share it.\n\n"{title}"\n\nReturn a JSON object and nothing else:\n- "occupations": list of objects, sorted alphabetically by "english"\n  - "occupation": ESCO preferred label\n  - "english": the same label a second time (for an English title the two fields are equal)\n  - "isco": ISCO-08 unit group code (string of 4 digits)',
    ),
    "es": (
        'El título de puesto "{title}" es una denominación de más de una ocupación de ESCO. Enumera todas las ocupaciones de ESCO que lo llevan.\nResponde solo con JSON: {"occupations": [...]}, donde cada elemento es un objeto con "occupation" (el término preferente de ESCO en español, con «masculino/femenino» cuando ESCO da las dos formas), "english" (el término preferente de ESCO en inglés) e "isco" (el código de 4 dígitos del grupo primario de la CIUO-08, como cadena). Ordena los elementos alfabéticamente por "english".',
        'Título de puesto: {title}\n\nEste título es ambiguo en ESCO: varias ocupaciones lo tienen como término preferente o alternativo. Devuélvelas todas en JSON y nada más, con la forma {"occupations": [{"occupation": "<término preferente de ESCO en español, escrito como en ESCO>", "english": "<término preferente de ESCO en inglés>", "isco": "<código de 4 dígitos del grupo primario de la CIUO-08 (ISCO-08)>"}]}, en orden alfabético del valor de "english".',
        '¿A qué ocupaciones de ESCO puede referirse el título «{title}»? Designa más de una. Contesta con un único objeto JSON cuya única clave, "occupations", contiene una lista ordenada por el término en inglés; cada entrada tiene tres campos de texto: "occupation" (término preferente de ESCO en español, con las dos formas de género separadas por una barra si ESCO las da), "english" (término preferente de ESCO en inglés) e "isco" (código del grupo primario de la CIUO-08, 4 dígitos).',
        'En ESCO, el título "{title}" no remite a una sola ocupación. Indica todas las ocupaciones de las que es denominación.\nFormato de salida, solo JSON: un objeto con la clave "occupations", una lista en orden alfabético de "english". Cada elemento: {"occupation": término preferente de ESCO en español (como lo escribe ESCO, «masculino/femenino» si da los dos), "english": término preferente de ESCO en inglés, "isco": código del grupo primario de la CIUO-08 como cadena de 4 dígitos}.',
        'Un técnico de selección ha escrito "{title}". ESCO usa ese título para varias ocupaciones distintas. Enumera las candidatas.\nResponde con JSON, sin comentarios: {"occupations": [...]}. De cada candidata indica "occupation" (su término preferente en ESCO en español, tal como lo escribe ESCO), "english" (su término preferente en ESCO en inglés) e "isco" (su código de 4 dígitos del grupo primario de la CIUO-08, como cadena). Ordena la lista alfabéticamente por "english".',
        'Desambigua el siguiente título de puesto enumerando todas las ocupaciones de ESCO que lo comparten.\n\n"{title}"\n\nDevuelve un objeto JSON y nada más:\n- "occupations": lista de objetos, ordenada alfabéticamente por "english"\n  - "occupation": término preferente de ESCO, en español (con «masculino/femenino» cuando ESCO da las dos formas)\n  - "english": término preferente de ESCO en inglés\n  - "isco": código del grupo primario de la CIUO-08 (cadena de 4 dígitos)',
    ),
    "pt": (
        'O título profissional "{title}" é uma designação de mais de uma profissão da ESCO. Enumera todas as profissões da ESCO que o têm.\nResponde apenas com JSON: {"occupations": [...]}, em que cada elemento é um objeto com "occupation" (o termo preferencial da ESCO em português, com «masculino/feminino» quando a ESCO dá as duas formas), "english" (o termo preferencial da ESCO em inglês) e "isco" (o código de 4 dígitos do grupo base da CITP-08, como string). Ordena os elementos alfabeticamente por "english".',
        'Título profissional: {title}\n\nEste título é ambíguo na ESCO: várias profissões têm-no como termo preferencial ou alternativo. Devolve-as todas em JSON e nada mais, com a forma {"occupations": [{"occupation": "<termo preferencial da ESCO em português, escrito como na ESCO>", "english": "<termo preferencial da ESCO em inglês>", "isco": "<código de 4 dígitos do grupo base da CITP-08 (ISCO-08)>"}]}, por ordem alfabética do valor de "english".',
        'A que profissões da ESCO se pode referir o título «{title}»? Designa mais de uma. Responde com um único objeto JSON cuja única chave, "occupations", contém uma lista ordenada pelo termo em inglês; cada entrada tem três campos de texto: "occupation" (termo preferencial da ESCO em português, com as duas formas de género separadas por uma barra se a ESCO as der), "english" (termo preferencial da ESCO em inglês) e "isco" (código do grupo base da CITP-08, 4 dígitos).',
        'Na ESCO, o título "{title}" não remete para uma única profissão. Indica todas as profissões de que é designação.\nFormato de saída, apenas JSON: um objeto com a chave "occupations", uma lista por ordem alfabética de "english". Cada elemento: {"occupation": termo preferencial da ESCO em português (como a ESCO o escreve, «masculino/feminino» se der os dois), "english": termo preferencial da ESCO em inglês, "isco": código do grupo base da CITP-08 como string de 4 dígitos}.',
        'Um técnico de recrutamento escreveu "{title}". A ESCO usa esse título para várias profissões distintas. Enumera as candidatas.\nResponde com JSON, sem comentários: {"occupations": [...]}. Para cada candidata indica "occupation" (o seu termo preferencial na ESCO em português, tal como a ESCO o escreve), "english" (o seu termo preferencial na ESCO em inglês) e "isco" (o seu código de 4 dígitos do grupo base da CITP-08, como string). Ordena a lista alfabeticamente por "english".',
        'Desambigua o título profissional seguinte, enumerando todas as profissões da ESCO que o partilham.\n\n"{title}"\n\nDevolve um objeto JSON e nada mais:\n- "occupations": lista de objetos, ordenada alfabeticamente por "english"\n  - "occupation": termo preferencial da ESCO, em português (com «masculino/feminino» quando a ESCO dá as duas formas)\n  - "english": termo preferencial da ESCO em inglês\n  - "isco": código do grupo base da CITP-08 (string de 4 dígitos)',
    ),
}

PIVOT_TEMPLATES = {
    "en": (
        'Give the Spanish and Portuguese ESCO preferred labels for the occupation behind this English job title.\nJob title: "{title}"\nReply with a JSON object only: "es" is the ESCO preferred label in Spanish (Spain) and "pt" the ESCO preferred label in Portuguese (Portugal), each written as ESCO writes it, with the masculine and feminine forms separated by a slash where ESCO gives both.',
        'How does ESCO name the occupation "{title}" in Spanish and in Portuguese? Answer with JSON and nothing else: {"es": "<ESCO preferred label in Spanish; \'masculine/feminine\' when ESCO gives both forms>", "pt": "<ESCO preferred label in Portuguese; \'masculine/feminine\' when ESCO gives both forms>"}.',
        'English job title: {title}\n\nFind the ESCO occupation this title belongs to and return its preferred labels in two languages. Output one JSON object with exactly two string keys: "es" (the Spanish ESCO preferred label) and "pt" (the Portuguese ESCO preferred label). Keep ESCO\'s spelling, including both gender forms joined by "/" when ESCO lists them.',
        'A job advert written in English has to be indexed for Spain and Portugal. For the title "{title}", give the ESCO preferred label of the occupation in Spanish and in Portuguese. JSON only, in the form {"es": ..., "pt": ...}; both values are strings written exactly as in ESCO (masculine and feminine forms separated by a slash when ESCO has both).',
        'Translate this job title through ESCO, not word for word: identify the ESCO occupation, then give its preferred label in Spanish and in Portuguese.\n\n"{title}"\n\nReturn only a JSON object:\n- "es": ESCO preferred label in Spanish (Spain), with "masculine/feminine" when ESCO gives both\n- "pt": ESCO preferred label in Portuguese (Portugal), with "masculine/feminine" when ESCO gives both',
        'What are the Spanish and the Portuguese ESCO preferred labels of the occupation called "{title}" in English? Respond with a single JSON object and no other text. Its keys are "es" for the Spanish label and "pt" for the Portuguese label; write each label as ESCO does, keeping the two gender forms separated by "/" where they exist.',
    ),
    "es": (
        '¿Cuál es el término preferente de ESCO en inglés para la ocupación a la que corresponde este título de puesto en español?\nTítulo: "{title}"\nResponde solo con un objeto JSON con una única clave, "english", cuyo valor es el término preferente de ESCO en inglés, tal como lo escribe ESCO.',
        '¿Cómo llama ESCO en inglés a la ocupación «{title}»? Contesta con JSON y nada más: {"english": "<término preferente de ESCO en inglés>"}.',
        'Título de puesto en español: {title}\n\nIdentifica la ocupación de ESCO a la que pertenece este título y devuelve su término preferente en inglés. La salida es un objeto JSON con exactamente una clave de texto: "english" (el término preferente de ESCO en inglés, escrito como en ESCO).',
        'Hay que indexar en inglés una oferta de empleo redactada en español. Para el título "{title}", da el término preferente en inglés de la ocupación de ESCO. Solo JSON, con la forma {"english": ...}; el valor es una cadena escrita exactamente como en ESCO.',
        'Traduce este título de puesto a través de ESCO, no palabra por palabra: identifica la ocupación de ESCO y da su término preferente en inglés.\n\n"{title}"\n\nDevuelve únicamente un objeto JSON:\n- "english": término preferente de la ocupación en ESCO, en inglés',
        '¿Qué término preferente tiene en la versión inglesa de ESCO la ocupación que en español se llama "{title}"? Responde con un único objeto JSON, sin más texto. Su única clave es "english" y su valor, el término inglés tal como lo escribe ESCO.',
    ),
    "pt": (
        'Qual é o termo preferencial da ESCO em inglês para a profissão a que corresponde este título profissional em português?\nTítulo: "{title}"\nResponde apenas com um objeto JSON com uma única chave, "english", cujo valor é o termo preferencial da ESCO em inglês, tal como a ESCO o escreve.',
        'Como é que a ESCO designa em inglês a profissão «{title}»? Responde com JSON e nada mais: {"english": "<termo preferencial da ESCO em inglês>"}.',
        'Título profissional em português: {title}\n\nIdentifica a profissão da ESCO a que este título pertence e devolve o seu termo preferencial em inglês. A saída é um objeto JSON com exatamente uma chave de texto: "english" (o termo preferencial da ESCO em inglês, escrito como na ESCO).',
        'É preciso indexar em inglês uma oferta de emprego redigida em português. Para o título "{title}", dá o termo preferencial em inglês da profissão da ESCO. Apenas JSON, com a forma {"english": ...}; o valor é uma string escrita exatamente como na ESCO.',
        'Traduz este título profissional através da ESCO, não palavra a palavra: identifica a profissão da ESCO e dá o seu termo preferencial em inglês.\n\n"{title}"\n\nDevolve unicamente um objeto JSON:\n- "english": termo preferencial da profissão na ESCO, em inglês',
        'Que termo preferencial tem na versão inglesa da ESCO a profissão que em português se chama "{title}"? Responde com um único objeto JSON, sem mais texto. A única chave é "english" e o valor é o termo inglês tal como a ESCO o escreve.',
    ),
}

FROM_DESCRIPTION_TEMPLATES = {
    "en": (
        'The text below describes one ESCO occupation. The name of the occupation has been replaced by a neutral phrase ("these workers"). Identify the occupation.\n\nDescription: {description}\n\nReply with a JSON object only: "occupation" is the ESCO preferred label of the occupation in English, as ESCO writes it, and "isco" is its 4-digit ISCO-08 unit group code, as a string.',
        'Which ESCO occupation is described here? Its name is hidden behind "these workers".\n\n{description}\n\nAnswer with JSON and nothing else: {"occupation": "<ESCO preferred label in English>", "isco": "<4-digit ISCO-08 unit group code>"}.',
        'Read this occupation description, in which "these workers" stands in for the name of the occupation:\n\n"{description}"\n\nName the occupation. Output a single JSON object with two string fields: "occupation" (the preferred label ESCO gives it, in English) and "isco" (the four digits of its ISCO-08 unit group).',
        'Description of an occupation, with its title masked as "these workers":\n{description}\n\nTask: give the ESCO occupation that this description belongs to. Return JSON only, with the keys "occupation" (ESCO preferred label, English, spelled as in ESCO) and "isco" (ISCO-08 unit group code, a string of 4 digits).',
        'A job description has lost its title; the workers are only called "these workers". Recover the ESCO occupation.\n\n{description}\n\nGive your answer as a JSON object, with nothing before or after it:\n- "occupation": ESCO preferred label of the occupation, in English\n- "isco": ISCO-08 unit group code (string of 4 digits)',
        'From the description alone, say which ESCO occupation this is. The placeholder "these workers" replaces the occupation\'s own name.\n\nDescription: {description}\n\nRespond with JSON, no commentary: {"occupation": ESCO preferred label in English, "isco": ISCO-08 unit group code as a 4-character string}.',
    ),
    "es": (
        'El texto siguiente describe una ocupación de ESCO. El nombre de la ocupación se ha sustituido por una expresión neutra («estos profesionales»). Identifica la ocupación.\n\nDescripción: {description}\n\nResponde solo con un objeto JSON: "occupation" es el término preferente de la ocupación en ESCO, en español, tal como lo escribe ESCO (con las formas masculina y femenina separadas por una barra cuando ESCO da las dos), e "isco" es el código de 4 dígitos de su grupo primario de la CIUO-08, como cadena.',
        '¿Qué ocupación de ESCO se describe aquí? Su nombre está oculto tras «estos profesionales».\n\n{description}\n\nContesta con JSON y nada más: {"occupation": "<término preferente de ESCO en español; «masculino/femenino» si ESCO da los dos géneros>", "isco": "<código de 4 dígitos del grupo primario de la CIUO-08 (ISCO-08)>"}.',
        'Lee esta descripción de una ocupación, en la que «estos profesionales» sustituye al nombre de la ocupación:\n\n"{description}"\n\nDi de qué ocupación se trata. La salida es un único objeto JSON con dos campos de texto: "occupation" (el término preferente que le da ESCO, en español y escrito como en ESCO, con las dos formas de género separadas por «/» cuando existan) e "isco" (los cuatro dígitos de su grupo primario de la CIUO-08).',
        'Descripción de una ocupación, con el título oculto como «estos profesionales»:\n{description}\n\nTarea: indica la ocupación de ESCO a la que pertenece esta descripción. Devuelve solo JSON, con las claves "occupation" (término preferente de ESCO en español; si ESCO da masculino y femenino, las dos formas separadas por una barra) e "isco" (código del grupo primario de la CIUO-08, cadena de 4 dígitos).',
        'Una descripción de puesto ha perdido su título; a los trabajadores solo se les llama «estos profesionales». Recupera la ocupación de ESCO.\n\n{description}\n\nDa la respuesta como un objeto JSON, sin nada antes ni después:\n- "occupation": término preferente de la ocupación en ESCO, en español (con «masculino/femenino» cuando ESCO da las dos formas)\n- "isco": código del grupo primario de la CIUO-08 (cadena de 4 dígitos)',
        'Solo a partir de la descripción, di qué ocupación de ESCO es. La expresión «estos profesionales» sustituye al nombre propio de la ocupación.\n\nDescripción: {description}\n\nResponde con JSON, sin comentarios: {"occupation": término preferente de ESCO en español, escrito como en ESCO (las dos formas de género separadas por «/» si ESCO las da), "isco": código del grupo primario de la CIUO-08 como cadena de 4 caracteres}.',
    ),
    "pt": (
        'O texto seguinte descreve uma profissão da ESCO. O nome da profissão foi substituído por uma expressão neutra («estes profissionais»). Identifica a profissão.\n\nDescrição: {description}\n\nResponde apenas com um objeto JSON: "occupation" é o termo preferencial da profissão na ESCO, em português, tal como a ESCO o escreve (com as formas masculina e feminina separadas por uma barra quando a ESCO dá as duas), e "isco" é o código de 4 dígitos do respetivo grupo base da CITP-08, como string.',
        'Que profissão da ESCO é descrita aqui? O nome está escondido atrás de «estes profissionais».\n\n{description}\n\nResponde com JSON e nada mais: {"occupation": "<termo preferencial da ESCO em português; «masculino/feminino» se a ESCO der os dois géneros>", "isco": "<código de 4 dígitos do grupo base da CITP-08 (ISCO-08)>"}.',
        'Lê esta descrição de uma profissão, em que «estes profissionais» substitui o nome da profissão:\n\n"{description}"\n\nDiz de que profissão se trata. A saída é um único objeto JSON com dois campos de texto: "occupation" (o termo preferencial que a ESCO lhe dá, em português e escrito como na ESCO, com as duas formas de género separadas por «/» quando existem) e "isco" (os quatro dígitos do respetivo grupo base da CITP-08).',
        'Descrição de uma profissão, com o título ocultado como «estes profissionais»:\n{description}\n\nTarefa: indica a profissão da ESCO a que esta descrição pertence. Devolve apenas JSON, com as chaves "occupation" (termo preferencial da ESCO em português; se a ESCO der masculino e feminino, as duas formas separadas por uma barra) e "isco" (código do grupo base da CITP-08, string de 4 dígitos).',
        'Uma descrição de funções perdeu o título; os trabalhadores são apenas referidos como «estes profissionais». Recupera a profissão da ESCO.\n\n{description}\n\nDá a resposta como um objeto JSON, sem nada antes nem depois:\n- "occupation": termo preferencial da profissão na ESCO, em português (com «masculino/feminino» quando a ESCO dá as duas formas)\n- "isco": código do grupo base da CITP-08 (string de 4 dígitos)',
        'Apenas a partir da descrição, diz que profissão da ESCO é esta. A expressão «estes profissionais» substitui o nome próprio da profissão.\n\nDescrição: {description}\n\nResponde com JSON, sem comentários: {"occupation": termo preferencial da ESCO em português, escrito como na ESCO (as duas formas de género separadas por «/» se a ESCO as der), "isco": código do grupo base da CITP-08 como string de 4 caracteres}.',
    ),
}

DESCRIBE_TEMPLATES = {
    "en": (
        'Describe the ESCO occupation "{title}": what do people in this job do? Write {length} of plain prose in English, in the third person, as a single paragraph. No heading, no list, no JSON.',
        'Write a short job description for "{title}", as an occupations reference would give it. Length: {length}. Format: one paragraph of plain English text in the third person, with no title line, bullet points or markup.',
        'What does a worker with the job title "{title}" do? Answer in {length}, in English, as one plain paragraph written in the third person (no lists, no headings, no JSON).',
        'Occupation: {title}\n\nWrite the description of this occupation: the main tasks and responsibilities of the people who do it. Output plain prose only, in English, in the third person, {length}, one paragraph.',
        'For a careers guide, explain in {length} what the work of "{title}" consists of. Reply with a single paragraph of plain English prose in the third person and nothing else: no heading, no bullet points, no JSON.',
        'Summarise the tasks of the occupation "{title}" in {length}. The answer must be plain text in English, in the third person, in one paragraph, without lists, headings or any markup.',
    ),
    "es": (
        'Describe la ocupación de ESCO "{title}": ¿qué hacen las personas que la ejercen? Escribe {length} de texto corrido en español, en tercera persona y en un solo párrafo. Sin título, sin listas y sin JSON.',
        'Redacta una breve descripción del puesto "{title}", como la daría un repertorio de ocupaciones. Extensión: {length}. Formato: un párrafo de texto corrido en español, en tercera persona, sin línea de título, viñetas ni marcas de formato.',
        '¿Qué hace quien trabaja como "{title}"? Escribe {length}, en español, en un único párrafo de texto corrido y en tercera persona (sin listas, sin encabezados, sin JSON).',
        'Ocupación: {title}\n\nEscribe la descripción de esta ocupación: las tareas y responsabilidades principales de quienes la ejercen. La salida es solo texto corrido, en español y en tercera persona: {length}, en un único párrafo.',
        'Para una guía de orientación profesional, explica en qué consiste el trabajo de "{title}". Escribe {length}, en un único párrafo de texto corrido en español y en tercera persona, y nada más: sin título, sin viñetas y sin JSON.',
        'Resume las tareas de la ocupación "{title}". Extensión de la respuesta: {length}. Debe ser texto sin formato en español, en tercera persona y en un solo párrafo, sin listas, encabezados ni marcas.',
    ),
    "pt": (
        'Descreve a profissão da ESCO "{title}": o que fazem as pessoas que a exercem? Escreve {length} de texto corrido em português, na terceira pessoa e num só parágrafo. Sem título, sem listas e sem JSON.',
        'Redige uma breve descrição do cargo "{title}", como a daria um repertório de profissões. Extensão: {length}. Formato: um parágrafo de texto corrido em português, na terceira pessoa, sem linha de título, marcadores ou marcas de formatação.',
        'O que faz quem trabalha como "{title}"? Responde em {length}, em português, com um único parágrafo de texto corrido escrito na terceira pessoa (sem listas, sem cabeçalhos, sem JSON).',
        'Profissão: {title}\n\nEscreve a descrição desta profissão: as principais tarefas e responsabilidades de quem a exerce. A saída é apenas prosa, em português, na terceira pessoa, {length}, um parágrafo.',
        'Para um guia de orientação profissional, explica em {length} em que consiste o trabalho de "{title}". Responde com um único parágrafo de prosa em português, na terceira pessoa, e nada mais: sem título, sem marcadores e sem JSON.',
        'Resume as tarefas da profissão "{title}" em {length}. A resposta deve ser texto simples em português, na terceira pessoa e num só parágrafo, sem listas, cabeçalhos ou marcas.',
    ),
}

# (one sentence, two to MAX_SENTENCES sentences), filling {length} above.
DESCRIBE_LENGTHS = {
    "en": ("one sentence", "2 to 4 sentences"),
    "es": ("una sola frase", "entre 2 y 4 frases"),
    "pt": ("uma só frase", "2 a 4 frases"),
}

HIERARCHY_TEMPLATES = {
    "en": (
        'Place the ESCO occupation "{title}" in the ESCO and ISCO-08 hierarchy.\nReply with a JSON object only, with two keys. "broader": the ESCO preferred label, in English, of the broader ESCO occupation directly above it, or null if it sits directly under an ISCO-08 unit group. "isco_path": a list of four objects, from the ISCO-08 major group (1 digit) down to the unit group (4 digits), each {"code": "<the digits, as a string>", "title": "<the group\'s name in English>"}.',
        'Where does "{title}" sit in ESCO? Answer with JSON and nothing else: {"broader": <ESCO preferred label in English of its broader ESCO occupation, or null when its parent is an ISCO-08 unit group>, "isco_path": [{"code": "<1-digit major group>", "title": "<name>"}, {"code": "<2-digit sub-major group>", "title": "<name>"}, {"code": "<3-digit minor group>", "title": "<name>"}, {"code": "<4-digit unit group>", "title": "<name>"}]}. Group names are the ISCO-08 names in English.',
        'Occupation: {title}\n\nGive its parent occupation in ESCO and its ISCO-08 classification path. Output one JSON object. Key "broader" holds the English ESCO preferred label of the more general ESCO occupation it is a narrower form of; use null when there is none between it and the ISCO-08 unit group. Key "isco_path" holds exactly four items ordered from major group to unit group; each item has "code" (a string of 1, 2, 3 and 4 digits respectively) and "title" (the English name of the ISCO-08 group).',
        'For the ESCO occupation "{title}", return the hierarchy above it as JSON only.\n- "broader": preferred label (English) of the ESCO occupation one level up, or null if the level above is the ISCO-08 unit group\n- "isco_path": the four ISCO-08 groups it falls under, widest first (major, sub-major, minor, unit), as objects with "code" (string) and "title" (English group name)',
        'Classify "{title}" (an ESCO occupation). I need two things in a single JSON object and no other text: "broader", the ESCO preferred label in English of its broader occupation in ESCO (null if it hangs directly from ISCO-08), and "isco_path", the list of its ISCO-08 major, sub-major, minor and unit groups in that order, each written as {"code": "...", "title": "..."} with the code as a string and the title in English.',
        'What is the broader ESCO occupation of "{title}", and which ISCO-08 groups contain it? Respond with JSON, no commentary. Shape: {"broader": string or null, "isco_path": list of 4 objects}. "broader" is the ESCO preferred label in English of the parent occupation, null when the parent is an ISCO-08 unit group. "isco_path" runs from the 1-digit major group to the 4-digit unit group; every object has "code" (digits as a string) and "title" (the group\'s English name).',
    ),
    "es": (
        'Sitúa la ocupación de ESCO "{title}" en la jerarquía de ESCO y de la CIUO-08 (ISCO-08).\nResponde solo con un objeto JSON con dos claves. "broader": el término preferente de ESCO, en español (con «masculino/femenino» cuando ESCO da las dos formas), de la ocupación de ESCO más general situada justo por encima, o null si depende directamente de un grupo primario de la CIUO-08. "isco_path": una lista de cuatro objetos, desde el gran grupo de la CIUO-08 (1 dígito) hasta el grupo primario (4 dígitos), cada uno {"code": "<los dígitos, como cadena>", "title": "<nombre del grupo en español>"}.',
        '¿Dónde se sitúa "{title}" en ESCO? Contesta con JSON y nada más: {"broader": <término preferente de ESCO en español de su ocupación más general en ESCO, escrito como en ESCO, o null cuando su nivel superior es un grupo primario de la CIUO-08>, "isco_path": [{"code": "<gran grupo, 1 dígito>", "title": "<nombre>"}, {"code": "<subgrupo principal, 2 dígitos>", "title": "<nombre>"}, {"code": "<subgrupo, 3 dígitos>", "title": "<nombre>"}, {"code": "<grupo primario, 4 dígitos>", "title": "<nombre>"}]}. Los nombres de los grupos son los de la CIUO-08 (ISCO-08) en español.',
        'Ocupación: {title}\n\nIndica su ocupación superior en ESCO y su ruta de clasificación en la CIUO-08 (ISCO-08). La salida es un objeto JSON. La clave "broader" contiene el término preferente de ESCO en español (las dos formas de género separadas por una barra si ESCO las da) de la ocupación más general de la que es una forma más específica; usa null cuando no hay ninguna entre ella y el grupo primario de la CIUO-08. La clave "isco_path" contiene exactamente cuatro elementos ordenados del gran grupo al grupo primario; cada elemento tiene "code" (una cadena de 1, 2, 3 y 4 dígitos respectivamente) y "title" (el nombre del grupo de la CIUO-08 en español).',
        'Para la ocupación de ESCO "{title}", devuelve la jerarquía que tiene por encima, solo en JSON.\n- "broader": término preferente (en español, como lo escribe ESCO) de la ocupación de ESCO del nivel inmediatamente superior, o null si el nivel superior es el grupo primario de la CIUO-08\n- "isco_path": los cuatro grupos de la CIUO-08 (ISCO-08) a los que pertenece, del más amplio al más concreto (gran grupo, subgrupo principal, subgrupo, grupo primario), como objetos con "code" (cadena) y "title" (nombre del grupo en español)',
        'Clasifica "{title}" (una ocupación de ESCO). Necesito dos cosas en un único objeto JSON y sin más texto: "broader", el término preferente de ESCO en español de su ocupación más general en ESCO, con «masculino/femenino» si ESCO da los dos géneros (null si depende directamente de la CIUO-08), e "isco_path", la lista de su gran grupo, subgrupo principal, subgrupo y grupo primario de la CIUO-08 (ISCO-08), en ese orden, cada uno escrito como {"code": "...", "title": "..."} con el código como cadena y el título en español.',
        '¿Cuál es la ocupación más general de "{title}" en ESCO y qué grupos de la CIUO-08 (ISCO-08) la contienen? Responde con JSON, sin comentarios. Forma: {"broader": cadena o null, "isco_path": lista de 4 objetos}. "broader" es el término preferente de ESCO en español de la ocupación superior, tal como lo escribe ESCO, o null cuando el nivel superior es un grupo primario de la CIUO-08. "isco_path" va del gran grupo de 1 dígito al grupo primario de 4 dígitos; cada objeto tiene "code" (dígitos como cadena) y "title" (nombre del grupo en español).',
    ),
    "pt": (
        'Situa a profissão da ESCO "{title}" na hierarquia da ESCO e da CITP-08 (ISCO-08).\nResponde apenas com um objeto JSON com duas chaves. "broader": o termo preferencial da ESCO, em português (com «masculino/feminino» quando a ESCO dá as duas formas), da profissão da ESCO mais geral que está imediatamente acima, ou null se depender diretamente de um grupo base da CITP-08. "isco_path": uma lista de quatro objetos, do grande grupo da CITP-08 (1 dígito) ao grupo base (4 dígitos), cada um {"code": "<os dígitos, como string>", "title": "<nome do grupo em português>"}.',
        'Onde se situa "{title}" na ESCO? Responde com JSON e nada mais: {"broader": <termo preferencial da ESCO em português da sua profissão mais geral na ESCO, escrito como na ESCO, ou null quando o nível superior é um grupo base da CITP-08>, "isco_path": [{"code": "<grande grupo, 1 dígito>", "title": "<nome>"}, {"code": "<subgrande grupo, 2 dígitos>", "title": "<nome>"}, {"code": "<subgrupo, 3 dígitos>", "title": "<nome>"}, {"code": "<grupo base, 4 dígitos>", "title": "<nome>"}]}. Os nomes dos grupos são os da CITP-08 (ISCO-08) em português.',
        'Profissão: {title}\n\nIndica a profissão superior na ESCO e o percurso de classificação na CITP-08 (ISCO-08). A saída é um objeto JSON. A chave "broader" contém o termo preferencial da ESCO em português (as duas formas de género separadas por uma barra se a ESCO as der) da profissão mais geral de que esta é uma forma mais específica; usa null quando não há nenhuma entre ela e o grupo base da CITP-08. A chave "isco_path" contém exatamente quatro elementos ordenados do grande grupo ao grupo base; cada elemento tem "code" (uma string de 1, 2, 3 e 4 dígitos, respetivamente) e "title" (o nome do grupo da CITP-08 em português).',
        'Para a profissão da ESCO "{title}", devolve a hierarquia que tem por cima, apenas em JSON.\n- "broader": termo preferencial (em português, como a ESCO o escreve) da profissão da ESCO do nível imediatamente superior, ou null se o nível superior for o grupo base da CITP-08\n- "isco_path": os quatro grupos da CITP-08 (ISCO-08) a que pertence, do mais amplo ao mais específico (grande grupo, subgrande grupo, subgrupo, grupo base), como objetos com "code" (string) e "title" (nome do grupo em português)',
        'Classifica "{title}" (uma profissão da ESCO). Preciso de duas coisas num único objeto JSON e sem mais texto: "broader", o termo preferencial da ESCO em português da sua profissão mais geral na ESCO, com «masculino/feminino» se a ESCO der os dois géneros (null se depender diretamente da CITP-08), e "isco_path", a lista do seu grande grupo, subgrande grupo, subgrupo e grupo base da CITP-08 (ISCO-08), por esta ordem, cada um escrito como {"code": "...", "title": "..."} com o código como string e o título em português.',
        'Qual é a profissão mais geral de "{title}" na ESCO e que grupos da CITP-08 (ISCO-08) a contêm? Responde com JSON, sem comentários. Forma: {"broader": string ou null, "isco_path": lista de 4 objetos}. "broader" é o termo preferencial da ESCO em português da profissão superior, tal como a ESCO o escreve, ou null quando o nível superior é um grupo base da CITP-08. "isco_path" vai do grande grupo de 1 dígito ao grupo base de 4 dígitos; cada objeto tem "code" (dígitos como string) e "title" (nome do grupo em português).',
    ),
}

SIBLINGS_TEMPLATES = {
    "en": (
        'Raw job title: "{title}"\n\nCandidate ESCO occupations:\n{options}\n\nWhich candidate is the ESCO occupation this job title belongs to? Reply with a JSON object only: {"choice": x}, where x is the letter of the right candidate (one of {letters}) or "none" if none of the candidates is the occupation.',
        'In ESCO, "{title}" is an alternative label of exactly one occupation. Is it one of these?\n{options}\n\nAnswer with JSON and nothing else, in the form {"choice": "<letter>"}. Allowed values: {letters}, or "none" when the occupation is not in the list.',
        'Pick the ESCO occupation that the job title "{title}" is a label of.\n\n{options}\n\nThe candidates are closely related, and the right one may be missing. Output a single JSON object with one key, "choice", whose value is the letter of your pick ({letters}) or the string "none" if no candidate is right.',
        'Job title to classify: {title}\n\nOptions (ESCO preferred labels):\n{options}\n\nReturn JSON only: {"choice": ...}. Use the letter of the occupation whose ESCO labels include this title, one of {letters}; use "none" if it is not among the options.',
        'A CV says "{title}". Which of the following ESCO occupations is that?\n{options}\n\nRespond with a JSON object and no commentary. Its only key is "choice"; its value is one of {letters}, or "none" if the title belongs to an occupation that is not listed.',
        'Match the title to its ESCO occupation.\n\nTitle: "{title}"\n{options}\n\nGive the answer as JSON, with nothing before or after it: {"choice": x}, where x is one of {letters} or "none". Answer "none" only when none of the lettered occupations has this title as a label.',
    ),
    "es": (
        'Título de puesto sin normalizar: "{title}"\n\nOcupaciones candidatas de ESCO:\n{options}\n\n¿Cuál de las candidatas es la ocupación de ESCO a la que pertenece este título? Responde solo con un objeto JSON: {"choice": x}, donde x es la letra de la candidata correcta (una de {letters}) o "none" si ninguna de las candidatas es la ocupación.',
        'En ESCO, "{title}" es un término alternativo de una sola ocupación. ¿Es alguna de estas?\n{options}\n\nContesta con JSON y nada más, con la forma {"choice": "<letra>"}. Valores permitidos: {letters}, o "none" cuando la ocupación no está en la lista.',
        'Elige la ocupación de ESCO de la que el título de puesto "{title}" es una denominación.\n\n{options}\n\nLas candidatas están muy relacionadas entre sí y puede que falte la correcta. La salida es un único objeto JSON con una clave, "choice", cuyo valor es la letra elegida ({letters}) o la cadena "none" si ninguna candidata es correcta.',
        'Título de puesto por clasificar: {title}\n\nOpciones (términos preferentes de ESCO):\n{options}\n\nDevuelve solo JSON: {"choice": ...}. Usa la letra de la ocupación entre cuyas denominaciones de ESCO figura este título, una de {letters}; usa "none" si no está entre las opciones.',
        'En un currículum pone "{title}". ¿A cuál de las siguientes ocupaciones de ESCO corresponde?\n{options}\n\nResponde con un objeto JSON y sin comentarios. Su única clave es "choice"; su valor es una de {letters}, o "none" si el título pertenece a una ocupación que no aparece en la lista.',
        'Relaciona el título con su ocupación de ESCO.\n\nTítulo: "{title}"\n{options}\n\nDa la respuesta en JSON, sin nada antes ni después: {"choice": x}, donde x es una de {letters} o "none". Responde "none" solo cuando ninguna de las ocupaciones con letra tenga este título entre sus denominaciones.',
    ),
    "pt": (
        'Título profissional por normalizar: "{title}"\n\nProfissões candidatas da ESCO:\n{options}\n\nQual das candidatas é a profissão da ESCO a que este título pertence? Responde apenas com um objeto JSON: {"choice": x}, em que x é a letra da candidata certa (uma de {letters}) ou "none" se nenhuma das candidatas for a profissão.',
        'Na ESCO, "{title}" é um termo alternativo de uma única profissão. É alguma destas?\n{options}\n\nResponde com JSON e nada mais, com a forma {"choice": "<letra>"}. Valores permitidos: {letters}, ou "none" quando a profissão não está na lista.',
        'Escolhe a profissão da ESCO de que o título profissional "{title}" é uma designação.\n\n{options}\n\nAs candidatas estão muito relacionadas entre si e a certa pode faltar. A saída é um único objeto JSON com uma chave, "choice", cujo valor é a letra escolhida ({letters}) ou a string "none" se nenhuma candidata estiver certa.',
        'Título profissional a classificar: {title}\n\nOpções (termos preferenciais da ESCO):\n{options}\n\nDevolve apenas JSON: {"choice": ...}. Usa a letra da profissão entre cujas designações da ESCO figura este título, uma de {letters}; usa "none" se não estiver entre as opções.',
        'Num currículo lê-se "{title}". A qual das seguintes profissões da ESCO corresponde?\n{options}\n\nResponde com um objeto JSON e sem comentários. A única chave é "choice"; o valor é uma de {letters}, ou "none" se o título pertencer a uma profissão que não aparece na lista.',
        'Associa o título à respetiva profissão da ESCO.\n\nTítulo: "{title}"\n{options}\n\nDá a resposta em JSON, sem nada antes nem depois: {"choice": x}, em que x é uma de {letters} ou "none". Responde "none" apenas quando nenhuma das profissões com letra tiver este título entre as suas designações.',
    ),
}

TEMPLATES = {
    "title-normalise": NORMALISE_TEMPLATES,
    "title-candidates": CANDIDATES_TEMPLATES,
    "title-pivot": PIVOT_TEMPLATES,
    "title-from-description": FROM_DESCRIPTION_TEMPLATES,
    "describe-occupation": DESCRIBE_TEMPLATES,
    "occupation-hierarchy": HIERARCHY_TEMPLATES,
    "title-siblings": SIBLINGS_TEMPLATES,
}


def prompt(task, lang, key, **slots):
    """The user text: the template chosen by the item's key, with its slots filled."""
    templates = TEMPLATES[task][lang]
    text = templates[pick(f"{task}|{lang}|{key}", len(templates))]
    for name, value in slots.items():
        text = text.replace("{" + name + "}", value)
    return text


# ---------------------------------------------------------------------------
# Labels: cleaning, words, plural forms, trivial variants, ambiguity.
# ---------------------------------------------------------------------------

INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u00ad\ufeff"))
BROKEN_LABEL = re.compile(r"[~\\<>]")
WORD = re.compile(r"[^\W_]+")

# (singular ending, plural ending) on casefolded words without accents.
PLURAL_ENDINGS = {
    "en": (("", "s"), ("", "es"), ("y", "ies"), ("man", "men"), ("f", "ves"), ("fe", "ves")),
    "es": (("", "s"), ("", "es"), ("z", "ces")),
    "pt": (("", "s"), ("", "es"), ("ao", "oes"), ("ao", "aes"), ("al", "ais"), ("el", "eis"),
           ("il", "is"), ("ol", "ois"), ("ul", "uis"), ("m", "ns")),
}


def clean(text):
    """Text without invisible characters, with single spaces."""
    return " ".join(text.translate(INVISIBLE).split())


def fold(text):
    """Casefolded and without accents, for comparing words."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


@lru_cache(maxsize=None)
def words(text):
    """The folded words of a text, in order (cached: labels are compared many times)."""
    return tuple(fold(w) for w in WORD.findall(text))


def is_plural_of(lang, plural, singular):
    return any(
        singular.endswith(a) and plural == singular[: len(singular) - len(a)] + b
        for a, b in PLURAL_ENDINGS[lang]
    )


@lru_cache(maxsize=None)
def word_forms(lang, word):
    """A folded word with every singular its plural endings allow (a cheap rule)."""
    return frozenset([word] + [word[: len(word) - len(b)] + a for a, b in PLURAL_ENDINGS[lang]
                               if word.endswith(b) and len(word) > len(b) + 2])


def distinct_words(text, shortest=1):
    """The distinct folded words of a text, leaving out those shorter than `shortest`."""
    return [w for w in dict.fromkeys(words(text)) if len(w) >= shortest]


def common_words(lang, text, other, shortest=1):
    """How many distinct words of `text` are words of `other` too, plural endings ignored."""
    theirs = set().union(*(word_forms(lang, w) for w in distinct_words(other, shortest)))
    return sum(1 for w in distinct_words(text, shortest) if word_forms(lang, w) & theirs)


def slash_parts(pref):
    return [p.strip() for p in pref.split("/") if p.strip()]


def malformed(pref):
    """Why a slash label is not two clean gender forms as ESCO writes them, or None."""
    sides = pref.split("/")
    if len(sides) < 2:
        return None
    if not all(side.strip() for side in sides):
        return "empty side"
    if any(side != side.strip() for side in sides):
        return "space beside the slash"
    if len(sides) == 2 and sides[0].casefold() == sides[1].casefold():
        return "identical sides"
    return None


def gender_halves(pref):
    """The two forms of a 'masculine/feminine' preferred label, else nothing."""
    parts = slash_parts(pref)
    if pref.count("/") == 1 and len(parts) == 2 and len(parts[0].split()) == len(parts[1].split()):
        return parts
    return []


def is_trivial_variant(lang, label, pref):
    """True when `label` is `pref`, or one of its slash-separated forms, up to
    case, accents, spacing, hyphens and plural endings (a cheap similarity rule)."""
    lw = words(label)
    for base in [pref] + slash_parts(pref):
        bw = words(base)
        if "".join(lw) == "".join(bw):
            return True
        if len(lw) == len(bw) and all(
            x == y or is_plural_of(lang, x, y) or is_plural_of(lang, y, x) for x, y in zip(lw, bw)
        ):
            return True
    return False


Titles = namedtuple("Titles", "pref halves others")


@lru_cache(maxsize=None)
def titles(lang):
    """uri -> Titles: the preferred label as ESCO writes it, its gender forms,
    and the alternative and hidden labels (cleaned, broken ones left out)."""
    out = {}
    for uri, row in esco.occupations(lang).items():
        pref = clean(esco.pref(row))
        seen, others = {pref.casefold()}, []
        for label in map(clean, esco.other_labels(row)):
            if label and not BROKEN_LABEL.search(label) and label.casefold() not in seen:
                seen.add(label.casefold())
                others.append(label)
        out[uri] = Titles(pref, gender_halves(pref), others)
    return out


@lru_cache(maxsize=None)
def owners(lang):
    """casefolded title -> sorted tuple of the occupations it names in `lang`
    (as preferred label, gender form of it, alternative or hidden label)."""
    index = defaultdict(set)
    for uri, t in titles(lang).items():
        for label in [t.pref] + t.halves + t.others:
            index[label.casefold()].add(uri)
    return {k: tuple(sorted(v)) for k, v in index.items()}


def is_ambiguous(lang, title):
    return len(owners(lang)[title.casefold()]) > 1


@lru_cache(maxsize=None)
def label_index(lang):
    """word form -> the (occupation, label) pairs whose label has that word."""
    index = defaultdict(set)
    for uri, t in titles(lang).items():
        for label in [t.pref] + slash_parts(t.pref) + t.others:
            for word in distinct_words(label):
                for form in word_forms(lang, word):
                    index[form].add((uri, label.casefold()))
    return dict(index)


def carriers(lang, text):
    """The occupations with a label that has every word of `text` (plural endings ignored)."""
    index, found = label_index(lang), None
    for word in distinct_words(text):
        hits = set().union(*(index.get(form, ()) for form in word_forms(lang, word)))
        found = hits if found is None else found & hits
    return frozenset(uri for uri, _ in found or ())


@lru_cache(maxsize=None)
def specialisations(lang, uri):
    """The occupations whose labels carry the whole preferred label of `uri`
    (either gender form): by name they are narrower kinds of it."""
    pref = titles(lang)[uri].pref
    return frozenset().union(*(carriers(lang, form) for form in [pref] + slash_parts(pref)))


def is_generic(lang, uri, title):
    """True when `title` says too little to mean `uri` alone: all its words
    stand in a label of GENERIC_MIN_OTHERS or more other occupations that are
    not, by name, narrower kinds of `uri` ("driver" for 'hearse driver'). The
    preferred label and its gender and plural forms are never generic."""
    others = carriers(lang, title) - specialisations(lang, uri) - {uri}
    return len(others) >= GENERIC_MIN_OTHERS


def is_near_copy(lang, uri, title):
    """True when the title differs from the preferred label, or from one gender
    form of it, by about one word: the long words they share are at least
    NEAR_COPY_OVERLAP of all the long words of the two."""
    mine, pref = len(distinct_words(title, LONG_WORD)), titles(lang)[uri].pref
    for form in [pref] + slash_parts(pref):
        shared = common_words(lang, title, form, LONG_WORD)
        if shared and shared >= NEAR_COPY_OVERLAP * (mine + len(distinct_words(form, LONG_WORD)) - shared):
            return True
    return False


@lru_cache(maxsize=None)
def malformed_labels(lang):
    """Preferred label -> why it is malformed, for the labels ESCO published broken."""
    found = ((t.pref, malformed(t.pref)) for t in titles(lang).values())
    return {pref: why for pref, why in found if why}


def held_out_elsewhere(lang, key):
    """True when the casefolded title names a held-out occupation in another language."""
    return any(occ_split(uri) != TRAIN
               for other in LANGS if other != lang for uri in owners(other).get(key, ()))


def raw_titles(lang, uri):
    """Every title of an occupation as (text, trivial): the preferred label
    first (not marked trivial here), then its gender forms and the other labels."""
    t = titles(lang)[uri]
    out, seen = [(t.pref, False)], {t.pref.casefold()}
    for label in t.halves + t.others:
        if label.casefold() not in seen:
            seen.add(label.casefold())
            out.append((label, is_trivial_variant(lang, label, t.pref)))
    return out


def english(uri):
    return titles("en")[uri].pref


def isco(uri):
    return esco.occupations("en")[uri]["iscoGroup"]


@lru_cache(maxsize=None)
def uris():
    return tuple(sorted(esco.occupations("en")))


def rank(key):
    """A stable pseudo-random sort key."""
    return (pick(key, 1 << 32), key)


# ---------------------------------------------------------------------------
# Rules shared by the tasks.
# ---------------------------------------------------------------------------


def item(task, lang, key, concepts, user, answer, band=PLAIN, assistant=None):
    row = example(task, lang, item_split(concepts), user, answer, concepts, SOURCE, assistant)
    return Item(lang, key.casefold(), band, row)


def ranked(items, name):
    """Items in a stable pseudo-random order of their own for the rule `name`."""
    return sorted(items, key=lambda it: rank(f"{name}|{it.lang}|{it.key}"))


def strings(value):
    """Every string inside a target."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for inner in value.values():
            yield from strings(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from strings(inner)


def drop_shared_inputs(items, drops):
    """Drop every item whose input string is the input of another item too."""
    seen = Counter((it.lang, it.key) for it in items)
    kept = []
    for it in items:
        if seen[(it.lang, it.key)] > 1:
            drops[("input shared by several items", it.lang)] += 1
        else:
            kept.append(it)
    return kept


def close_room(far, trivial, near):
    """(trivial variants, near copies) a language's train rows may keep beside
    `far` other rows: trivial variants at most TRIVIAL_TRAIN_SHARE of the rows
    kept, both kinds together at most CLOSE_TRAIN_SHARE."""
    both = int(far * CLOSE_TRAIN_SHARE / (1 - CLOSE_TRAIN_SHARE))
    keep_trivial = min(trivial,
                       int(far * TRIVIAL_TRAIN_SHARE / (1 - CLOSE_TRAIN_SHARE)),
                       int((far + near) * TRIVIAL_TRAIN_SHARE / (1 - TRIVIAL_TRAIN_SHARE)))
    return keep_trivial, min(near, both - keep_trivial)


def limit_close(items, drops):
    """Keep trivial variants out of the eval splits, and trivial variants and
    near copies under their shares of each language's train rows (close_room)."""
    kept, close = [], defaultdict(list)
    for it in items:
        if it.band == TRIVIAL and it.row["split"] != TRAIN:
            drops[("trivial variant in eval", it.lang)] += 1
        elif it.band in (TRIVIAL, NEAR) and it.row["split"] == TRAIN:
            close[(it.lang, it.band)].append(it)
        else:
            kept.append(it)
    for lang in LANGS:
        far = sum(1 for it in kept if it.lang == lang and it.row["split"] == TRAIN)
        found = {band: ranked(close[(lang, band)], band) for band in (TRIVIAL, NEAR)}
        rooms = dict(zip((TRIVIAL, NEAR), close_room(far, len(found[TRIVIAL]), len(found[NEAR]))))
        for band, rows in found.items():
            kept.extend(rows[:rooms[band]])
            if len(rows) > rooms[band]:
                drops[(f"{band} over the train cap", lang)] += len(rows) - rooms[band]
    return kept


def drop_train_overlap(items, drops):
    """Drop a train row whose input string is also an eval input (same language)."""
    held = {(it.lang, it.key) for it in items if it.row["split"] != TRAIN}
    kept = []
    for it in items:
        if it.row["split"] == TRAIN and (it.lang, it.key) in held:
            drops[("train input also an eval input", it.lang)] += 1
        else:
            kept.append(it)
    return kept


def drop_held_out_elsewhere(items, drops):
    """Drop a train row whose input string names a held-out occupation in another language."""
    kept = []
    for it in items:
        if it.row["split"] == TRAIN and held_out_elsewhere(it.lang, it.key):
            drops[("train input names a held-out occupation in another language", it.lang)] += 1
        else:
            kept.append(it)
    return kept


def drop_malformed_eval(items, drops):
    """Drop an eval row whose target holds a preferred label ESCO published malformed."""
    broken = set().union(*(malformed_labels(lang) for lang in LANGS))
    kept = []
    for it in items:
        if it.row["split"] != TRAIN and any(text in broken for text in strings(it.row["answer"])):
            drops[("eval target is a malformed ESCO label", it.lang)] += 1
        else:
            kept.append(it)
    return kept


def in_order(items):
    return sorted(items, key=lambda it: (it.lang, it.key, it.row["id"]))


def finish(items, drops):
    """Apply the rules every task shares (the share caps last, so that they
    hold on the rows written), then put the items in a stable order."""
    for rule in (drop_shared_inputs, drop_train_overlap, drop_held_out_elsewhere, drop_malformed_eval, limit_close):
        items = rule(items, drops)
    return in_order(items)


# ---------------------------------------------------------------------------
# title-normalise and title-candidates
# ---------------------------------------------------------------------------


def normalise_answer(lang, uri):
    code = isco(uri)
    return {
        "occupation": titles(lang)[uri].pref,
        "english": english(uri),
        "isco": code,
        "isco_title": esco.isco_groups(lang)[code],
    }


def unusable(lang, uri, title):
    """Why a label cannot be a single-answer input for its occupation, or None."""
    if is_ambiguous(lang, title):
        return "ambiguous title"
    if is_generic(lang, uri, title):
        return "generic title"
    return None


def build_title_normalise():
    """Alternative and hidden labels -> the occupation. The preferred label and
    its gender forms are inputs too, but as trivial variants: train only, capped.
    Near copies of the preferred label are capped in train as well."""
    task, items, drops = "title-normalise", [], Counter()
    for lang in LANGS:
        for uri in uris():
            for position, (title, trivial) in enumerate(raw_titles(lang, uri)):
                why = unusable(lang, uri, title)
                if why:
                    drops[(why, lang)] += 1
                    continue
                band = TRIVIAL if trivial or position == 0 else NEAR if is_near_copy(lang, uri, title) else PLAIN
                user = prompt(task, lang, title, title=title)
                items.append(item(task, lang, title, [uri], user, normalise_answer(lang, uri), band))
    return finish(items, drops), drops


def candidate_entry(lang, uri):
    return {"occupation": titles(lang)[uri].pref, "english": english(uri), "isco": isco(uri)}


def shared_titles(lang):
    """(title as first written, owners) for every title naming several occupations."""
    written = {}
    for uri in uris():
        for title, _ in raw_titles(lang, uri):
            written.setdefault(title.casefold(), title)
    return [(written[k], o) for k, o in sorted(owners(lang).items()) if len(o) > 1]


def build_title_candidates():
    """A title shared by several occupations -> all of them, when they share a split."""
    task, items, drops = "title-candidates", [], Counter()
    for lang in LANGS:
        for title, occupations in shared_titles(lang):
            if len(occupations) > MAX_CANDIDATE_OCCUPATIONS:
                drops[("names too many occupations", lang)] += 1
            elif len({occ_split(u) for u in occupations}) > 1:
                drops[("occupations in different splits", lang)] += 1
            else:
                entries = sorted((candidate_entry(lang, u) for u in occupations),
                                 key=lambda e: (e["english"].casefold(), e["english"]))
                user = prompt(task, lang, title, title=title)
                items.append(item(task, lang, title, occupations, user, {"occupations": entries}))
    return finish(one_eval_row_per_answer(items, drops), drops), drops


def one_eval_row_per_answer(items, drops):
    """Keep one eval row per language and set of occupations: the two gender
    forms of a shared title would otherwise ask the same question twice."""
    kept, seen = [], set()
    for it in ranked(items, "candidates"):
        answer = (it.lang, tuple(it.row["concepts"]))
        if it.row["split"] != TRAIN and answer in seen:
            drops[("same answer as another eval row", it.lang)] += 1
        else:
            seen.add(answer)
            kept.append(it)
    return kept


# ---------------------------------------------------------------------------
# title-pivot
# ---------------------------------------------------------------------------


def pivot_eval_form(lang, uri):
    """The one form of a held-out occupation's preferred label that is an eval
    input: the label as ESCO writes it for PIVOT_EVAL_SLASH_PERCENT of the
    'masculine/feminine' labels, else one of the two gender forms."""
    t = titles(lang)[uri]
    halves = [half for half in t.halves if not is_ambiguous(lang, half)]
    if not halves or pick(f"pivot|slash|{lang}|{uri}", 100) < PIVOT_EVAL_SLASH_PERCENT:
        return t.pref
    return halves[pick(f"pivot|form|{lang}|{uri}", len(halves))]


def pivot_sources(lang, uri):
    """(title, trivial) inputs of one occupation: every label in es and pt; in
    en the preferred label and a few alternatives that are not variants of it.
    Of the forms of a held-out preferred label only pivot_eval_form is not trivial."""
    labels = raw_titles(lang, uri)
    if lang == "en":
        plain = [x for x in labels[1:] if not x[1] and not unusable(lang, uri, x[0])]
        plain.sort(key=lambda x: rank(f"pivot|{uri}|{x[0]}"))
        return labels[:1] + plain[:PIVOT_EN_ALTERNATIVES]
    if occ_split(uri) == TRAIN:
        return labels
    t, chosen = titles(lang)[uri], pivot_eval_form(lang, uri)
    forms = {form.casefold() for form in [t.pref] + t.halves}
    return [(title, title != chosen if title.casefold() in forms else trivial) for title, trivial in labels]


def pivot_answer(lang, uri):
    if lang == "en":
        return {"es": titles("es")[uri].pref, "pt": titles("pt")[uri].pref}
    return {"english": english(uri)}


def build_title_pivot():
    """es or pt title -> the English preferred label; en title -> es and pt ones."""
    task, items, drops = "title-pivot", [], Counter()
    for lang in LANGS:
        for uri in uris():
            answer = pivot_answer(lang, uri)
            targets = {v.casefold() for v in answer.values()}
            for title, trivial in pivot_sources(lang, uri):
                why = unusable(lang, uri, title)
                if why:
                    drops[(why, lang)] += 1
                elif title.casefold() in targets:
                    drops[("source identical to target", lang)] += 1
                else:
                    user = prompt(task, lang, title, title=title)
                    items.append(item(task, lang, title, [uri], user, answer, TRIVIAL if trivial else PLAIN))
    return finish(items, drops), drops


# ---------------------------------------------------------------------------
# title-from-description: masking the occupation's own labels
# ---------------------------------------------------------------------------

# Word before the label -> (replacement when the label is singular, when plural).
# The replacement takes the place of that word and the label together.
DETERMINERS = {
    "en": {"the": ("this worker", "these workers")},
    "es": {
        "los": (None, "estos profesionales"), "las": (None, "estas profesionales"),
        "el": ("este profesional", None), "la": ("esta profesional", None),
        "del": ("de este profesional", None), "al": ("a este profesional", None),
    },
    "pt": {
        "os": (None, "estes profissionais"), "as": (None, "estas profissionais"),
        "o": ("este profissional", None),
        "dos": (None, "destes profissionais"), "das": (None, "destas profissionais"),
        "do": ("deste profissional", None), "da": ("desta profissional", None),
        "aos": (None, "a estes profissionais"), "ao": ("a este profissional", None),
        "pelos": (None, "por estes profissionais"), "pelas": (None, "por estas profissionais"),
        "pelo": ("por este profissional", None), "pela": ("por esta profissional", None),
    },
}
BARE_PLURAL = {"en": "these workers"}  # a plural label opening a sentence with no determiner
# After the opening label these words mean only part of a longer name was matched.
CONTINUES_NAME = {
    "en": {"in", "of", "for", "at", "on", "and", "or"},
    "es": {"de", "del", "en", "para", "y", "e", "o"},
    "pt": {"de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "para", "e", "ou"},
}
SENTENCE_END = (".", "!", "?", ":")


def description(lang, uri):
    """The ESCO description as one clean paragraph."""
    return clean(esco.occupations(lang)[uri]["description"]).rstrip("\\ ")


def label_forms(lang, uri):
    """The word sequence of every label of the occupation, longest first."""
    t = titles(lang)[uri]
    forms = {tuple(words(x)) for x in [t.pref] + slash_parts(t.pref) + t.others}
    return sorted((f for f in forms if f), key=lambda f: (-len(f), f))


def match_kind(lang, tokens, start, form):
    """0 when `form` is not at tokens[start:]; 2 when it is there with a word
    in the plural; 1 otherwise (as written, or with a plural word of the label
    in the singular: 'rail operation manager' for 'rail operations manager')."""
    if start + len(form) > len(tokens):
        return 0
    plural = False
    for offset, word in enumerate(form):
        token = tokens[start + offset]
        if is_plural_of(lang, token, word):
            plural = True
        elif token != word and not is_plural_of(lang, word, token):
            return 0
    return 2 if plural else 1


def occurrences(lang, tokens, forms):
    """(first token, one past the last, plural?) of each label in the text, left to right."""
    found, i = [], 0
    while i < len(tokens):
        hit = next(((f, k) for f in forms for k in [match_kind(lang, tokens, i, f)] if k), None)
        if hit:
            found.append((i, i + len(hit[0]), hit[1] == 2))
            i += len(hit[0])
        else:
            i += 1
    return found


def with_determiner(lang, text, spans, first, plural):
    """(start offset, phrase) replacing the determiner before token `first` and
    the label after it, or None when there is no determiner this rule knows."""
    if not first or text[spans[first - 1][1]:spans[first][0]] != " ":
        return None
    start, end = spans[first - 1]
    singular_phrase, plural_phrase = DETERMINERS[lang].get(text[start:end].casefold(), (None, None))
    phrase = plural_phrase if plural or singular_phrase is None else singular_phrase
    if phrase is None or (start and text[start - 1] == "/"):
        return None
    return start, phrase.capitalize() if text[start].isupper() else phrase


def replacement(lang, text, spans, first, plural):
    """(start offset, phrase) that replaces the label starting at token `first`,
    or None when no rule gives clean grammar."""
    swap = with_determiner(lang, text, spans, first, plural)
    if swap:
        return swap
    before = text[: spans[first][0]].rstrip()
    if plural and lang in BARE_PLURAL and (not before or before.endswith(SENTENCE_END)):
        return spans[first][0], BARE_PLURAL[lang].capitalize()
    return None


def mask_description(lang, uri):
    """(masked text, None) or (None, why it could not be masked cleanly)."""
    text = description(lang, uri)
    spans = [m.span() for m in WORD.finditer(text)]
    tokens = [fold(text[a:b]) for a, b in spans]
    forms = label_forms(lang, uri)
    found = occurrences(lang, tokens, forms)
    if not found or found[0][0] > 1:
        return None, "description does not open with a label"
    if found[0][1] < len(tokens) and tokens[found[0][1]] in CONTINUES_NAME[lang]:
        return None, "opening label is part of a longer name"
    pieces, cursor = [], 0
    for position, (first, end, plural) in enumerate(found):
        swap = replacement(lang, text, spans, first, plural)
        # A later mention in the singular is often not the worker (a machine, a
        # field of study with the same name), so it is never rewritten.
        if swap is None or swap[0] < cursor or (position and not plural):
            return None, "a mention has no clean replacement"
        pieces += [text[cursor:swap[0]], swap[1]]
        cursor = spans[end - 1][1]
    masked = "".join(pieces) + text[cursor:]
    if occurrences(lang, words(masked), forms):
        return None, "a label survives the masking"
    return masked, None


def build_title_from_description():
    """The description with the occupation's labels masked -> the occupation."""
    task, items, drops = "title-from-description", [], Counter()
    for lang in LANGS:
        for uri in uris():
            masked, why = mask_description(lang, uri)
            if why:
                drops[(why, lang)] += 1
                continue
            answer = {"occupation": titles(lang)[uri].pref, "isco": isco(uri)}
            user = prompt(task, lang, masked, description=masked)
            items.append(item(task, lang, masked, [uri], user, answer))
    return finish(items, drops), drops


# ---------------------------------------------------------------------------
# describe-occupation
# ---------------------------------------------------------------------------

SENTENCE_BREAK = re.compile(r"[.!?](?=\s+[A-ZÀ-Þ]|\s*$)")


def sentence_count(text):
    """Sentences by a cheap rule: an end mark followed by a capital or the end."""
    return len(SENTENCE_BREAK.findall(text))


def build_describe_occupation():
    """Preferred label -> the ESCO description; the prompt asks for its length."""
    task, items, drops = "describe-occupation", [], Counter()
    for lang in LANGS:
        for uri in uris():
            title, text = titles(lang)[uri].pref, description(lang, uri)
            n = sentence_count(text)
            if is_ambiguous(lang, title):
                drops[("ambiguous title", lang)] += 1
            elif not text.endswith((".", "!", "?")):
                drops[("description not a finished sentence", lang)] += 1
            elif n > MAX_SENTENCES:
                drops[("description longer than %d sentences" % MAX_SENTENCES, lang)] += 1
            else:
                length = DESCRIBE_LENGTHS[lang][0 if n == 1 else 1]
                user = prompt(task, lang, title, title=title, length=length)
                items.append(item(task, lang, title, [uri], user, text, assistant=text))
    return finish(items, drops), drops


# ---------------------------------------------------------------------------
# occupation-hierarchy
# ---------------------------------------------------------------------------


def isco_path(lang, uri):
    code, groups = isco(uri), esco.isco_groups(lang)
    return [{"code": code[:n], "title": groups[code[:n]]} for n in (1, 2, 3, 4)]


def build_occupation_hierarchy():
    """Preferred label -> the broader ESCO occupation (or null) and the ISCO-08 path."""
    task, items, drops = "occupation-hierarchy", [], Counter()
    parent = esco.occupation_parent()
    for lang in LANGS:
        for uri in uris():
            title = titles(lang)[uri].pref
            if is_ambiguous(lang, title):
                drops[("ambiguous title", lang)] += 1
                continue
            broader = parent.get(uri)
            answer = {
                "broader": titles(lang)[broader].pref if broader else None,
                "isco_path": isco_path(lang, uri),
            }
            concepts = [uri] + ([broader] if broader else [])
            items.append(item(task, lang, title, concepts, prompt(task, lang, title, title=title), answer))
    return finish(items, drops), drops


# ---------------------------------------------------------------------------
# title-siblings
# ---------------------------------------------------------------------------

LETTERS = "abcde"


@lru_cache(maxsize=None)
def minor_groups():
    """ISCO-08 minor group code (3 digits) -> the occupations under it, sorted."""
    groups = defaultdict(list)
    for uri in uris():
        groups[isco(uri)[:3]].append(uri)
    return dict(groups)


def shared_words(lang, title, label):
    """How many long words the title and a label have in common."""
    return common_words(lang, title, label, LONG_WORD)


def names_the_target(lang, uri, label):
    """True when an occupation's preferred label, or one gender form of it, is also a label of `uri`."""
    return any(uri in owners(lang)[form.casefold()] for form in [label] + gender_halves(label))


def sibling_pool(lang, uri, title):
    """Occupations of the ISCO minor group of `uri` that may stand beside it as
    wrong answers. Left out: an occupation whose preferred label is a label of
    `uri` too, one with a label that holds every word of the title (the title
    could mean it), and a held-out one when `uri` is a train occupation."""
    could_mean = carriers(lang, title)
    return [other for other in minor_groups()[isco(uri)[:3]]
            if other != uri and other not in could_mean
            and not names_the_target(lang, uri, titles(lang)[other].pref)
            and not is_trivial_variant(lang, title, titles(lang)[other].pref)
            and (occ_split(uri) != TRAIN or occ_split(other) == TRAIN)]


def siblings(lang, uri, title):
    """The wrong answers for `title`, best first: the occupations of the pool
    whose preferred label shares most long words with the title, each label
    once. For a held-out `uri` up to SIBLING_HELD_OUT_FIRST held-out ones lead,
    so that the right option is not the only label a trained model never saw."""
    key = f"siblings|{lang}|{title}"
    pool = sorted(sibling_pool(lang, uri, title),
                  key=lambda u: (-shared_words(lang, title, titles(lang)[u].pref), rank(f"{key}|{u}")))
    labels, out = set(), []
    for other in pool:
        label = titles(lang)[other].pref.casefold()
        if label not in labels:
            labels.add(label)
            out.append(other)
    if occ_split(uri) == TRAIN:
        return out
    first = [u for u in out if occ_split(u) != TRAIN][:SIBLING_HELD_OUT_FIRST]
    return first + [u for u in out if u not in first]


def overlap_choice(lang, title, labels):
    """What a word-overlap rule answers: the position of the one option that
    shares most long words with the title, "none" when no option shares one,
    None when several options tie."""
    scores = [shared_words(lang, title, label) for label in labels]
    best = max(scores)
    if not best:
        return "none"
    return scores.index(best) if scores.count(best) == 1 else None


def sibling_item(lang, uri, title):
    """One multiple-choice item, or None when the family is too small."""
    task, key = "title-siblings", f"siblings|{lang}|{title}"
    wrong = siblings(lang, uri, title)
    size = min(4 + pick(key + "|size", 2), len(wrong) + 1)
    if size < 4:
        return None
    absent = pick(key + "|none", 100) < SIBLING_NONE_PERCENT and len(wrong) >= size
    chosen = wrong[:size] if absent else wrong[: size - 1] + [uri]
    chosen.sort(key=lambda u: rank(f"{key}|order|{u}"))
    labels = [titles(lang)[u].pref for u in chosen]
    right = "none" if absent else chosen.index(uri)
    options = "\n".join(f"{LETTERS[i]}) {label}" for i, label in enumerate(labels))
    letters = ", ".join(f'"{c}"' for c in LETTERS[:size])
    answer = {"choice": right if absent else LETTERS[right]}
    user = prompt(task, lang, title, title=title, options=options, letters=letters)
    band = EASY if overlap_choice(lang, title, labels) == right else PLAIN
    return item(task, lang, title, chosen + [uri], user, answer, band)


def sibling_titles(lang, uri):
    """Up to SIBLING_TITLES labels of the occupation that are neither its
    preferred label, a trivial variant of it, shared with another occupation nor generic."""
    plain = [t for t, trivial in raw_titles(lang, uri)[1:] if not trivial and not unusable(lang, uri, t)]
    return sorted(plain, key=lambda t: rank(f"siblings|{lang}|{uri}|{t}"))[:SIBLING_TITLES]


def limit_easy(items, drops):
    """Per language and split keep at most SIBLING_EASY_SHARE of items the
    word-overlap rule answers right, and at most SIBLING_TRAIN_ROWS train rows."""
    groups = defaultdict(lambda: defaultdict(list))
    for it in ranked(items, "siblings|keep"):
        groups[(it.lang, it.row["split"])][it.band].append(it)
    kept = []
    for (lang, split), found in sorted(groups.items()):
        hard, easy = found[PLAIN], found[EASY]
        room = int(SIBLING_TRAIN_ROWS * (1 - SIBLING_EASY_SHARE)) if split == TRAIN else len(hard)
        easy_room = int(min(len(hard), room) * SIBLING_EASY_SHARE / (1 - SIBLING_EASY_SHARE))
        kept += hard[:room] + easy[:easy_room]
        drops[("word-overlap rule right, over its share", lang)] += max(0, len(easy) - easy_room)
        drops[("over the train cap", lang)] += max(0, len(hard) - room)
    return kept


def build_title_siblings():
    """Raw title + four or five lettered sibling occupations -> the letter, or "none"."""
    items, drops = [], Counter()
    for lang in LANGS:
        for uri in uris():
            for title in sibling_titles(lang, uri):
                made = sibling_item(lang, uri, title)
                if made is None:
                    drops[("fewer than 3 usable siblings", lang)] += 1
                else:
                    items.append(made)
    return in_order(limit_easy(finish(items, drops), drops)), drops


# ---------------------------------------------------------------------------
# Everything
# ---------------------------------------------------------------------------

BUILDERS = {
    "title-normalise": build_title_normalise,
    "title-candidates": build_title_candidates,
    "title-pivot": build_title_pivot,
    "title-from-description": build_title_from_description,
    "describe-occupation": build_describe_occupation,
    "occupation-hierarchy": build_occupation_hierarchy,
    "title-siblings": build_title_siblings,
}


def build():
    """task -> (items, what the rules left out) for the seven tasks; writes nothing."""
    return {task: BUILDERS[task]() for task in TASKS}


def format_counts(counts):
    lines = ["%-24s %-7s %7s %7s %7s" % (("task", "split") + LANGS)]
    for task in TASKS:
        for split in SPLITS:
            cells = tuple(counts[task][split][lang] for lang in LANGS)
            lines.append("%-24s %-7s %7d %7d %7d" % ((task, split) + cells))
    return "\n".join(lines)


def drop_table(drops):
    """task -> rule -> lang -> rows the rule left out."""
    return {
        task: {rule: {lang: drops[task].get((rule, lang), 0) for lang in LANGS}
               for rule in sorted({r for r, _ in drops[task]})}
        for task in TASKS
    }


def format_drops(table):
    lines = ["%-24s %-60s %7s %7s %7s" % (("task", "left out because") + LANGS)]
    for task in TASKS:
        for rule, by_lang in table[task].items():
            lines.append("%-24s %-60s %7d %7d %7d" % ((task, rule) + tuple(by_lang[lang] for lang in LANGS)))
    return "\n".join(lines)


def band_table(built):
    """task -> split -> band -> lang -> rows, for the tasks whose items are not all plain."""
    out = {}
    for task, (items, _) in built.items():
        seen = Counter((it.row["split"], it.band, it.lang) for it in items)
        bands = [band for band in (PLAIN, NEAR, TRIVIAL, EASY) if any(b == band for _, b, _ in seen)]
        if bands != [PLAIN]:
            out[task] = {split: {band: {lang: seen[(split, band, lang)] for lang in LANGS} for band in bands}
                         for split in SPLITS}
    return out


def format_bands(table):
    lines = ["%-24s %-7s %-20s %7s %7s %7s" % (("task", "split", "band") + LANGS)]
    for task, by_split in table.items():
        for split, by_band in by_split.items():
            for band, by_lang in by_band.items():
                lines.append("%-24s %-7s %-20s %7d %7d %7d" % ((task, split, band) + tuple(by_lang[l] for l in LANGS)))
    return "\n".join(lines)


def malformed_table():
    """lang -> reason -> the malformed preferred labels, as ESCO publishes them."""
    out = {}
    for lang in LANGS:
        by_reason = defaultdict(list)
        for pref, why in sorted(malformed_labels(lang).items()):
            by_reason[why].append(pref)
        out[lang] = dict(sorted(by_reason.items()))
    return out


def main():
    """Build and write every task; print and return the count table task -> split -> lang."""
    built, counts = build(), {}
    for task, (items, _) in built.items():
        stats = write_task(task, [it.row for it in items])
        counts[task] = {s: {lang: stats[s].get(lang, 0) for lang in LANGS} for s in SPLITS}
    report = {
        "counts": counts,
        "left_out": drop_table({task: dropped for task, (_, dropped) in built.items()}),
        "bands": band_table(built),
        "malformed_labels": malformed_table(),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    (OUT / "gold" / "occupations-report.json").write_text(text, encoding="utf-8")
    print(format_counts(counts))
    print()
    print(format_drops(report["left_out"]))
    print()
    print(format_bands(report["bands"]))
    return counts


if __name__ == "__main__":
    import argparse
    # no options: --help and a mistyped argument stop here, before anything is read or written
    argparse.ArgumentParser(prog="python3 -m gold.occupations", description=(__doc__ or "").strip().splitlines()[0]).parse_args()
    main()
