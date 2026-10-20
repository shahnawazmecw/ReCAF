"""Highlights and cover letter (.docx, Times New Roman) for the Information Fusion submission."""
import os

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt

import content as C
from results_blocks import V

HERE = os.path.dirname(os.path.abspath(__file__))


def doc_tnr():
    d = Document()
    st = d.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    return d


def highlights():
    d = doc_tnr()
    p = d.add_paragraph(); r = p.add_run('Highlights'); r.bold = True
    for h in C.HIGHLIGHTS:
        assert len(h) <= 85
        d.add_paragraph('• ' + h)
    d.save(os.path.join(HERE, 'Highlights.docx'))


def cover_letter():
    d = doc_tnr()
    paras = [
        'Dear Editor-in-Chief,',
        f'We submit the manuscript "{C.TITLE}" for consideration as a research article in Information Fusion.',
        'Intrusion detection in IoT deployments increasingly fuses network flows, host logs and device telemetry, but '
        'existing detectors assume that every source is correct. A single stuck, noisy or deliberately replayed source '
        'can then corrupt the fused decision without any warning to the operator. The manuscript proposes ReCAF, a '
        'reliability- and cost-aware evidential fusion framework that tracks the trustworthiness of each source without '
        'labels, gates misbehaving sources out of the fusion, reports which source is at fault, and queries expensive '
        'telemetry only when the fused uncertainty requires it.',
        f'The evaluation uses time-aligned network, Windows, Linux and IoT telemetry, a chronological split, 19 fault and '
        f'tampering scenarios applied identically to all methods, and six recent intrusion detectors from IEEE and '
        f'Elsevier venues re-implemented on the same data. Over {V["n"]} seeds, ReCAF keeps a macro-F1 of at least '
        f'{V["h_worst"]:.3f} in every scenario, while the re-implemented detectors fall to {V["bp_worst"]:.3f} or below, '
        f'and cost-aware acquisition preserves accuracy while fetching about {V["share_t10"]:.0f}% of the raw telemetry. '
        'All settings are chosen on validation data only, and the limitations of the study are discussed openly.',
        'The work fits the scope of Information Fusion through its contributions to multi-source evidential fusion, '
        'source reliability estimation and fusion under faulty and adversarial inputs, applied to intrusion detection '
        'and network security.',
        'The manuscript is original, has not been published previously and is not under consideration elsewhere. All '
        'authors have approved the submission and declare no competing interests. The code is publicly '
        'available at https://github.com/shahnawazmecw/ReCAF, and the TON_IoT data are public.',
        'Sincerely,',
        '[Corresponding author name, affiliation and e-mail]',
    ]
    for t in paras:
        d.add_paragraph(t)
    d.save(os.path.join(HERE, 'Cover_letter.docx'))


if __name__ == '__main__':
    highlights(); cover_letter(); print('saved Highlights.docx, Cover_letter.docx')
