# Language annotation

Write the instruction independently before looking at template examples. Record source and authorship truthfully. Annotate ordered canonical commands, descriptors, reference bindings, scope, unsupported capabilities and units. Leave unstated information absent. When two interpretations remain plausible, mark ambiguity and leave the contested choice unresolved. Keep candidate items out of training until another contributor checks the English against the target and adds a reviewer identifier. Record disagreements and adjudicate before moving an entire paraphrase family into one split.

Reserve independent human-authored and reviewed examples for final evaluation. Keep the Phase 5A and 5B held-out instructions and close paraphrases out of training. Run python -m scripts.validate_language_dataset on the merged file. The text similarity check is a heuristic; manually review families, paraphrases and semantic overlap.

The seed batch contains 120 synthetic unreviewed candidates and zero human-reviewed examples. Expansion targets by primary category are 200 basic, 300 spatial, 300 conversational, 300 multi-step, 200 multi-object, and 200 ambiguous or contradictory. Use tags for secondary properties, including temporal reversal, pronouns, numeric values, constraints, novel terms and unsupported actions.
