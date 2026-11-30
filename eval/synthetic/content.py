"""What the synthetic documents say: four templates filled with random names.

A document is described as data (``DocumentSpec``): sections of paragraphs
and tables, made of words. Each word of a person name points to its
``Occurrence``, which holds the label (the name the service should return)
and the hard-case tags. Nothing here draws anything: ``layout`` does that.

Sentences mark name slots as ``@0``, ``@1``…; text glued to a slot stays on
the name's first or last word (``(@0)``, ``@0's``, ``@0,``), as it would on
a page. Other blanks (``{region}``) are filled with ``str.format`` first.
"""

import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from eval.synthetic.names import NamePool, PersonName

# A word holding a name slot: text before it, the slot number, text after it.
NAME_SLOT = re.compile(r"^(?P<prefix>.*?)@(?P<slot>\d)(?P<suffix>.*)$")

TITLES = ("Dr.", "Prof.", "Ms.", "Mr.", "Mrs.")
# Share of name occurrences written with a title before them ("Dr. Ana Ruiz").
TITLE_SHARE = 0.12
# Share of body sentences that mention somebody.
NAME_SENTENCE_SHARE = 0.65

BODY_FONT_SIZE_PT = 11.0
HEADING_FONT_SIZE_PT = 15.0


@dataclass(frozen=True)
class Word:
    """One word as drawn on the page.

    Attributes:
        text: the word, with any glued punctuation (``"Ruiz,"``).
        occurrence: index of the name occurrence this word belongs to, or
            ``None`` for ordinary words (titles included: they are not part
            of the name nor of its box).
    """

    text: str
    occurrence: int | None = None


@dataclass(frozen=True)
class Occurrence:
    """One time a person name appears, and how it should be scored.

    Attributes:
        name: the label: the name the service should return (no title, no
            possessive, no punctuation), e.g. ``"Ana Ruiz"``.
        tags: hard-case tags, from the name itself and from where it is used.
    """

    name: str
    tags: frozenset[str]


@dataclass(frozen=True)
class Paragraph:
    """A run of words wrapped to the column width.

    Attributes:
        words: the words in reading order.
        font_size_pt: text size in points.
        bold: whether to use the bold font (headings).
        allow_forced_wrap: whether ``layout`` may push a name onto two lines
            (on in running text, off in short lines such as form fields).
    """

    words: tuple[Word, ...]
    font_size_pt: float = BODY_FONT_SIZE_PT
    bold: bool = False
    allow_forced_wrap: bool = True


@dataclass(frozen=True)
class Table:
    """A ruled table; the first row is the header.

    Attributes:
        column_fractions: share of the text width taken by each column.
        rows: every row is a tuple of cells, every cell a tuple of words.
    """

    column_fractions: tuple[float, ...]
    rows: tuple[tuple[tuple[Word, ...], ...], ...]


@dataclass(frozen=True)
class PageBreak:
    """Continue on a new page (one form per page)."""


Block = Paragraph | Table | PageBreak


@dataclass(frozen=True)
class Section:
    """Blocks that share a column layout.

    Attributes:
        column_count: 1, or 2 for a newspaper-like layout (no tables there).
        blocks: the content, in reading order.
    """

    column_count: int
    blocks: tuple[Block, ...]


@dataclass(frozen=True)
class DocumentSpec:
    """Everything needed to draw one document and to label it.

    Attributes:
        template: which template produced it (``memo``, ``minutes``…).
        font_name: a standard PDF font: ``helv``, ``tiro`` or ``cour``.
        sections: the content.
        occurrences: the name occurrences that words point to, by index.
    """

    template: str
    font_name: str
    sections: tuple[Section, ...]
    occurrences: tuple[Occurrence, ...]


class ContentBuilder:
    """Turns sentence templates into words, recording each name occurrence."""

    def __init__(self, names: NamePool, rng: random.Random) -> None:
        """Create a builder for one document.

        Args:
            names: where new person names come from.
            rng: the random generator for titles and filler values.
        """
        self._names = names
        self._rng = rng
        self.occurrences: list[Occurrence] = []

    def new_person(self) -> PersonName:
        """Draw a new person name (to mention the same person several times)."""
        return self._names.draw()

    def words(
        self,
        sentence: str,
        people: Sequence[PersonName] = (),
        context_tags: frozenset[str] = frozenset(),
        allow_title: bool = True,
    ) -> tuple[Word, ...]:
        """Split a sentence into words, putting a person name in each ``@n`` slot.

        Args:
            sentence: text with name slots ``@0``…``@9`` and no other blanks.
            people: the name for each slot; slots beyond the list get new names.
            context_tags: tags added to every occurrence in this sentence
                (``table_cell``, ``form_field``…).
            allow_title: whether a title may be put before the names.

        Returns:
            The words, with name words pointing to their new occurrence.
        """
        people_by_slot = list(people)
        words: list[Word] = []
        for token in sentence.split():
            slot_match = NAME_SLOT.match(token)
            if slot_match is None:
                words.append(Word(token))
                continue
            slot = int(slot_match["slot"])
            while len(people_by_slot) <= slot:
                people_by_slot.append(self.new_person())
            words.extend(
                self._name_words(
                    person=people_by_slot[slot],
                    prefix=slot_match["prefix"],
                    suffix=slot_match["suffix"],
                    context_tags=context_tags,
                    allow_title=allow_title,
                )
            )
        return tuple(words)

    def _name_words(
        self,
        person: PersonName,
        prefix: str,
        suffix: str,
        context_tags: frozenset[str],
        allow_title: bool,
    ) -> list[Word]:
        """Return the words of one name occurrence and record its label."""
        tags = set(person.tags | context_tags)
        words: list[Word] = []

        if allow_title and self._rng.random() < TITLE_SHARE:
            tags.add("title")
            # The prefix ("(") goes on the title, the first word on the page.
            words.append(Word(prefix + self._rng.choice(TITLES)))
            prefix = ""
        if suffix.startswith("'"):
            tags.add("possessive")

        occurrence_index = len(self.occurrences)
        self.occurrences.append(Occurrence(name=person.text, tags=frozenset(tags)))

        name_parts = person.text.split()
        name_parts[0] = prefix + name_parts[0]
        name_parts[-1] = name_parts[-1] + suffix
        words.extend(Word(part, occurrence_index) for part in name_parts)
        return words

    def pick(self, choices: Sequence[str]) -> str:
        """Return a random element of ``choices``."""
        return self._rng.choice(choices)

    def chance(self, share: float) -> bool:
        """Return True with probability ``share``."""
        return self._rng.random() < share

    def count(self, low: int, high: int) -> int:
        """Return a random integer from ``low`` to ``high`` inclusive."""
        return self._rng.randint(low, high)


# Filler values. Organisation and place names are on purpose: a good
# extractor must not report them as people.
DEPARTMENTS = ("Finance", "Engineering", "Human Resources", "Compliance", "Procurement")
PROJECTS = ("Atlas", "Orion", "Beacon", "Harbor", "Summit")
REGIONS = ("Iberia", "Northern Europe", "the Midwest", "the Pacific Northwest", "Benelux")
COMPANIES = ("Northwind Logistics", "Bayview Capital", "Redstone Analytics", "Lumen Systems")
COMMITTEES = ("Audit", "Risk", "Operations", "Investment")
ROLES = ("Analyst", "Engineering Manager", "Account Director", "Controller", "Legal Counsel")
COUNTRIES = ("Spain", "Germany", "France", "Italy", "Brazil", "Netherlands", "Sweden")
MONTHS = ("January", "March", "April", "June", "September", "October", "November")
# The 12 to 28 range is valid in every month.
FIRST_SAFE_DAY = 12
LAST_SAFE_DAY = 28

NAME_SENTENCES = (
    "@0 has been appointed as the new head of {department}, effective {date}.",
    "Please send any questions about the {project} rollout to @0 or @1.",
    "@0's team will present the revised budget at the next review.",
    "The office in {region}, led by @0, exceeded its targets for the quarter.",
    "Following the audit, @0 recommended postponing the migration until {date}.",
    "We thank @0 for coordinating the vendor selection with {company}.",
    "@0 and @1 will share responsibility for onboarding the new analysts.",
    "All travel requests above the limit now require approval from @0.",
    "@0 presented the {project} status report; the team is two weeks behind schedule.",
    "The committee asked @0 to review the contract terms with {company}.",
    "@0 noted that the expansion into {region} still needs regulatory approval.",
    "After a short discussion, the proposal from @0 was approved unanimously.",
    "Under the leadership of @0, the team closed {number} new accounts.",
    "Customer satisfaction improved after @0 redesigned the support process.",
    "The {project} pilot, managed by @0, will expand to two more sites.",
    "According to @0's analysis, delivery times fell by {percent} percent.",
)
PLAIN_SENTENCES = (
    "The board expects a final decision before the end of the quarter.",
    "Costs for the {project} programme remain within the approved range.",
    "Teams should update their forecasts in the shared planning sheet.",
    "Operating revenue in {region} grew by {percent} percent year over year.",
    "Training sessions will run every Tuesday until the end of {month}.",
    "The contract with {company} will be renewed for another two years.",
    "Headcount in {department} will stay flat until the review in {month}.",
    "The new reporting dashboard goes live on {date}.",
    "Supplier invoices older than sixty days must be escalated to {department}.",
    "The {project} data migration finished without customer impact.",
    "A follow-up session is planned for {date} at the office in {region}.",
    "Budget owners must confirm their figures before the end of {month}.",
)


def fill_blanks(sentence: str, content: ContentBuilder) -> str:
    """Fill the ``{name}`` blanks of a sentence with random filler values."""
    month = content.pick(MONTHS)
    day = content.count(FIRST_SAFE_DAY, LAST_SAFE_DAY)
    return sentence.format(
        department=content.pick(DEPARTMENTS),
        project=content.pick(PROJECTS),
        region=content.pick(REGIONS),
        company=content.pick(COMPANIES),
        month=month,
        date=f"{month} {day}, 2025",
        number=content.count(3, 40),
        percent=content.count(2, 30),
    )


def body_paragraph(
    content: ContentBuilder, sentence_count: int, context_tags: frozenset[str] = frozenset()
) -> Paragraph:
    """A paragraph of random sentences, most of them mentioning somebody."""
    words: list[Word] = []
    for _ in range(sentence_count):
        if content.chance(NAME_SENTENCE_SHARE):
            sentence = content.pick(NAME_SENTENCES)
        else:
            sentence = content.pick(PLAIN_SENTENCES)
        words.extend(content.words(fill_blanks(sentence, content), context_tags=context_tags))
    return Paragraph(tuple(words))


def heading(content: ContentBuilder, text: str) -> Paragraph:
    """A bold heading line (no names in it)."""
    return Paragraph(content.words(text), font_size_pt=HEADING_FONT_SIZE_PT, bold=True)


def field_line(
    content: ContentBuilder, label: str, value: str, people: Sequence[PersonName] = ()
) -> Paragraph:
    """A ``Label: value`` line; a name in the value is tagged ``form_field``."""
    words = content.words(
        f"{label}: {value}", people=people, context_tags=frozenset({"form_field"})
    )
    return Paragraph(words, allow_forced_wrap=False)


def build_memo(content: ContentBuilder) -> DocumentSpec:
    """An internal memo: To / From header, then a few body paragraphs."""
    blocks: list[Block] = [
        heading(content, "MEMORANDUM"),
        field_line(content, "To", "@0"),
        field_line(content, "From", "@0"),
        field_line(content, "Date", fill_blanks("{date}", content)),
        field_line(content, "Subject", fill_blanks("{project} planning update", content)),
    ]
    for _ in range(content.count(4, 9)):
        blocks.append(body_paragraph(content, sentence_count=content.count(2, 5)))
    return DocumentSpec("memo", "helv", (Section(1, tuple(blocks)),), tuple(content.occurrences))


def build_minutes(content: ContentBuilder) -> DocumentSpec:
    """Meeting minutes: attendee lists, discussion items and action items."""
    list_tags = frozenset({"name_list"})
    committee = content.pick(COMMITTEES)
    blocks: list[Block] = [
        heading(content, f"Minutes of the {committee} Committee"),
        field_line(content, "Date", fill_blanks("{date}", content)),
        Paragraph(content.words("Present: @0, @1, @2, @3 and @4.", context_tags=list_tags)),
        Paragraph(content.words("Apologies: @0 and @1.", context_tags=list_tags)),
    ]
    for item_number in range(1, content.count(4, 8) + 1):
        blocks.append(Paragraph(content.words(f"Item {item_number}."), bold=True))
        blocks.append(body_paragraph(content, sentence_count=content.count(2, 4)))
    blocks.append(Paragraph(content.words("Action items"), bold=True))
    for _ in range(content.count(2, 4)):
        action = fill_blanks("Action: @0 to circulate the revised figures by {date}.", content)
        blocks.append(Paragraph(content.words(action)))
    return DocumentSpec("minutes", "tiro", (Section(1, tuple(blocks)),), tuple(content.occurrences))


def build_form(content: ContentBuilder) -> DocumentSpec:
    """Customer due-diligence forms, one per page: ``Label: value`` fields."""
    blocks: list[Block] = []
    for form_number in range(content.count(1, 3)):
        if form_number > 0:
            blocks.append(PageBreak())
        customer = content.new_person()
        blocks.extend(
            [
                heading(content, "Customer Due Diligence Form"),
                field_line(content, "Reference", f"KYC-{content.count(1000, 9999)}"),
                field_line(content, "Full name", "@0", people=[customer]),
                field_line(content, "Nationality", content.pick(COUNTRIES)),
                field_line(content, "Account manager", "@0"),
                field_line(content, "Reviewed by", "@0"),
                field_line(content, "Approved by", "@0"),
            ]
        )
        # The customer is named again in running text, as on real forms.
        declaration = (
            "I, @0, confirm that the information provided in this form is complete "
            "and accurate, and I authorise @1 to verify it with {company}."
        )
        blocks.append(
            Paragraph(content.words(fill_blanks(declaration, content), people=[customer]))
        )
        blocks.append(body_paragraph(content, sentence_count=content.count(2, 4)))
    return DocumentSpec("form", "cour", (Section(1, tuple(blocks)),), tuple(content.occurrences))


def build_report(content: ContentBuilder) -> DocumentSpec:
    """An operations report: a staff table, then two-column running text."""
    cell_tags = frozenset({"table_cell"})
    header = tuple(content.words(label) for label in ("Name", "Role", "Region", "Start"))
    rows = [header]
    for _ in range(content.count(4, 7)):
        rows.append(
            (
                content.words("@0", context_tags=cell_tags, allow_title=False),
                content.words(content.pick(ROLES)),
                content.words(content.pick(COUNTRIES)),
                content.words(fill_blanks("{date}", content)),
            )
        )
    table = Table(column_fractions=(0.36, 0.26, 0.16, 0.22), rows=tuple(rows))
    title = fill_blanks("Quarterly Operations Report: {project}", content)
    column_tags = frozenset({"two_column"})
    column_blocks = tuple(
        body_paragraph(content, sentence_count=content.count(3, 5), context_tags=column_tags)
        for _ in range(content.count(5, 9))
    )
    sections = (
        Section(1, (heading(content, title), table)),
        Section(2, column_blocks),
    )
    return DocumentSpec("report", "helv", sections, tuple(content.occurrences))


TEMPLATES: dict[str, Callable[[ContentBuilder], DocumentSpec]] = {
    "memo": build_memo,
    "minutes": build_minutes,
    "form": build_form,
    "report": build_report,
}
