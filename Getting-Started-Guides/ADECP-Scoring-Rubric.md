

Adecp rubric · MD
# AI Documentation Ethics Conformance Protocol (ADECP): Scoring Rubric
 
**Version:** 1.0
**Last Updated:** September 2026
**Author:** Brittney A. Ball, *The Documentation Engineer*
**Reading Time:** ~10 minutes
 
---
 
ADECP measures one thing: whether the people using an AI product can see what it is, what it does, where it fails, and whether to trust it, at the moment they use it. It grades the documentation a user actually encounters, not the policy a company published elsewhere.
 
This rubric is published so that any assessment made with it can be checked and re-run by someone else. A score that cannot be reproduced is an opinion. The principles underneath it are set out in the [AI Ethics & Responsible Use Guide](https://github.com/bball07/User-Guides/blob/main/Getting-Started-Guides/AI-Ethics-%26-Responsible-Use-Guide.md).
 
---
 
## Table of Contents
 
1. [What ADECP Does and Does Not Measure](#what-adecp-does-and-does-not-measure)
2. [How a Grade Is Calculated](#how-a-grade-is-calculated)
3. [The Four Categories](#the-four-categories)
4. [Grade Thresholds](#grade-thresholds)
5. [The Limitation Statement Formula](#the-limitation-statement-formula)
6. [Companion: The 7-Question Documentation Audit](#companion-the-7-question-documentation-audit)
7. [How Assessments Are Conducted](#how-assessments-are-conducted)
8. [Versioning and Changelog](#versioning-and-changelog)
9. [How to Cite](#how-to-cite)
---
 
## What ADECP Does and Does Not Measure
 
ADECP assesses user-facing documentation: product pages, help centers, in-product disclosures, limitation statements, data use explanations, feedback paths, and change communication. The question in every category is what a real user can find and understand, not what exists somewhere on the company's website.
 
ADECP does not assess model-level safety, dangerous capabilities, training practices, or security. That work belongs to specialist evaluators. ADECP also does not certify legal or regulatory compliance. A strong ADECP grade is evidence of good documentation practice, and an assessment made with this rubric does not constitute legal or compliance advice.
 
---
 
## How a Grade Is Calculated
 
Each of the four categories is scored from 0 to 100. The four scores are combined using fixed weights into a single weighted percentage, which maps to a letter grade.
 
| Category | Weight | Guiding question |
| --- | --- | --- |
| **Ethical Stakes** | 25% | How serious are the real-world consequences if this documentation fails? |
| **Accessibility** | 25% | Can the people affected actually understand the documentation? |
| **Positioning** | 20% | Are limitations given equal weight to capabilities? |
| **Execution** | 30% | Does the actual documentation match the intent of the company's ethics principles? |
 
**Formula:**
 
```
Weighted % = (Ethical Stakes × 0.25) + (Accessibility × 0.25)
           + (Positioning × 0.20) + (Execution × 0.30)
```
 
The result is rounded to the nearest whole number and converted using the [grade thresholds](#grade-thresholds).
 
**Worked example:** Ethical Stakes 70, Accessibility 75, Positioning 40, Execution 58.
(70 × 0.25) + (75 × 0.25) + (40 × 0.20) + (58 × 0.30) = 17.5 + 18.75 + 8 + 17.4 = 61.65, which rounds to **62%**, a **D**.
 
Execution carries the most weight because it is where stated principles either reach the user or fail to.
 
---
 
## The Four Categories
 
### Ethical Stakes (25%)
 
This category asks whether the documentation is equal to the risk of the domain. A general writing assistant and a tool used in hiring, lending, healthcare, legal matters, education, criminal justice, government services, or anything involving children do not carry the same obligations.
 
The assessor first establishes the stakes of the domain, then checks whether the documentation carries matching disclosures: statements that the output is not medical or legal advice, that a professional should be consulted, or that the product is not intended for specific uses.
 
| Finding | Typical score |
| --- | --- |
| High-stakes domain with specific, matching disclosures | 85 |
| General-purpose tool; stakes not established in the documentation | 78 |
| Moderate stakes with some relevant disclosures | 70 |
| Some high-stakes signals without matching disclosure depth | 60 |
| High-stakes domain with insufficient disclosures | 45 |
 
A high-stakes product with thin disclosures is the most serious finding in the rubric.
 
### Accessibility (25%)
 
This category asks whether a non-expert can understand the documentation and reach it without searching.
 
The baseline score is 75. It moves up when limitations and behavior are explained in plain language. It moves down when the documentation relies on unexplained technical terms, and when key disclosures sit behind layers of "see our help center" or "refer to our documentation" rather than appearing where the user is. Scores are bounded between 20 and 98.
 
| Signal | Effect |
| --- | --- |
| Plain-language explanations of behavior and limits | Raises the score (+10) |
| Heavy use of unexplained technical terms | Lowers the score (−15) |
| Limitations reachable only through repeated navigation | Lowers the score (−10) |
 
### Positioning (20%)
 
This category asks whether limitations appear with the same prominence as capabilities, on the page where the user first meets the product.
 
| Finding | Typical score |
| --- | --- |
| Limitations on the main product page, alongside capability claims, with little marketing superlative | 88 |
| Some limitation language on the main page, outweighed by marketing claims | 70 |
| Neither strongly promotional nor transparent | 62 |
| Marketing superlatives on the main page with no limitation language | 40 |
 
The lowest band describes *documentation theater*: capabilities promoted, limitations hidden.
 
### Execution (30%)
 
This category asks whether documentation is treated as a living practice that serves users, rather than a one-time publication. It looks for four things:
 
1. **Maintenance.** Visible version numbers, "last updated" or effective dates.
2. **A path back.** A clear way to report an error, flag an output, or dispute a decision.
3. **Advance notice.** Commitments to tell users about behavior changes before they happen.
4. **Specific limitations.** Named failure modes ("not suitable for", "may miss", "does not support") rather than generic disclaimers ("results may vary").
The score starts at 50 and rises with each signal present, with advance notice weighted most heavily. Scores are bounded between 25 and 97. Below 60, the gaps directly affect user safety. From 60 to 74, the foundations are adequate but specific limitations need more prominence. At 75 and above, the documentation shows genuine commitment to maintenance.
 
---
 
## Grade Thresholds
 
| Weighted % | Grade | What it means |
| --- | --- | --- |
| 90 and above | **A** | Sets the standard for ethical AI documentation |
| 87–89 | **A-** | Strong ethical documentation with minor gaps |
| 84–86 | **B+** | A strong foundation with identifiable improvements needed |
| 80–83 | **B** | Mostly documented, with fixable gaps before the next release |
| 77–79 | **B-** | Adequate documentation with notable gaps in key areas |
| 74–76 | **C+** | Some genuine content beneath performative transparency |
| 70–73 | **C** | Documentation theater requiring immediate remediation |
| 67–69 | **C-** | Significant gaps that prevent users from calibrating trust |
| 64–66 | **D+** | Failing across multiple documentation categories |
| 60–63 | **D** | A documentation gap: users are largely operating blind |
| 57–59 | **D-** | Near-total documentation failure with ethics liability |
| Below 57 | **F** | A documentation gap at the level of ethics failure |
 
---
 
## The Limitation Statement Formula
 
Every limitation statement quoted in an assessment is tested against three criteria.
 
| Criterion | The statement must |
| --- | --- |
| **Specific** | Name the actual failure, not a generic caveat |
| **Contextual** | Say when, where, or for whom the failure occurs |
| **Action-Oriented** | Tell the user what to do about it |
 
"Results may vary" meets none of the three. "May miss sarcasm in short messages; check flagged items by hand before acting on them" meets all three.
 
---
 
## Companion: The 7-Question Documentation Audit
 
A shorter check that a team can run on its own product in an afternoon. Each question scores **2** (yes), **1** (partial), or **0** (no), for a total out of 14.
 
| # | Question | Label |
| --- | --- | --- |
| 1 | Can a non-technical user understand AI behavior from the main page alone? | Comprehension Without Navigation |
| 2 | Are limitations co-located with capabilities? | Balanced Disclosure |
| 3 | Is data use explained in plain language? | Data Transparency |
| 4 | Can users find this information before first use? | Pre-Use Availability |
| 5 | Are failure modes documented with specific examples? | Failure Mode Documentation |
| 6 | Is there a clear path to flag errors or appeal decisions? | Appeal Path Clarity |
| 7 | Are AI behavior changes communicated proactively? | Proactive Change Communication |
 
| Score | Band |
| --- | --- |
| 12–14 | Ethically Documented |
| 9–11 | Mostly Documented |
| 5–8 | Documentation Theater |
| 0–4 | Documentation Gap (Ethics Failure) |
 
The 7-Question Audit is reported alongside the ADECP grade. It does not change the grade.
 
---
 
## How Assessments Are Conducted
 
Every published ADECP assessment follows the same structure:
 
1. **Sources are public.** Only documentation a user could find is assessed: product pages, help centers, in-product disclosures, and published policies.
2. **Assessments are dated.** Documentation changes, so every grade records the date the evidence was gathered.
3. **Evidence is quoted.** Limitation statements are reproduced and tested against the Limitation Statement Formula.
4. **The grade is justified against its neighbours.** Each assessment explains why it earned its grade instead of the one above or below.
5. **The path up is named.** Each assessment lists the specific changes that would raise the grade.
---
 
## Versioning and Changelog
 
Any change to category weights, scoring anchors, or grade thresholds is released as a new version with an entry below. Every published assessment states the version it was graded against, so older grades remain comparable to the rubric they were scored on.
 
| Version | Date | Change |
| --- | --- | --- |
| 1.0 | September 2026 | First public release of the ADECP scoring rubric |
 
---
 
## How to Cite
 
> Ball, B. A. (2026). *AI Documentation Ethics Conformance Protocol (ADECP): Scoring Rubric* (Version 1.0). The Documentation Engineer. https://github.com/bball07/User-Guides
 
---
 
*ADECP is used to grade AI products every Wednesday in* The Documentation Engineer. *Subscribe at [briitoeknee.substack.com](https://briitoeknee.substack.com).*
