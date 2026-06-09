def add_contextual_prefix(children, parents_dict):
    """
    Prepend structured context to each child chunk before embedding.
    parents_dict: {parent_id: parent_chunk}
    """
    contextualized = []

    for child in children:
        meta = child["metadata"]
        parent = parents_dict.get(meta.get("parent_id"), {})
        parent_meta = parent.get("metadata", {})

        # Build context prefix from metadata
        lines = []

        section_path = meta.get("section_path") or parent_meta.get("section_path", "")
        if section_path:
            lines.append(f"Section: {section_path}")

        page = meta.get("page")
        if page:
            lines.append(f"Page: {page}")

        chunk_type = meta.get("chunk_type", "")
        if chunk_type:
            lines.append(f"Type: {chunk_type}")

        model_numbers = meta.get("model_numbers") or parent_meta.get("model_numbers", [])
        if model_numbers:
            lines.append(f"Models: {', '.join(model_numbers)}")

        fault_codes = meta.get("fault_codes") or parent_meta.get("fault_codes", [])
        if fault_codes:
            lines.append(f"Fault codes: {', '.join(fault_codes)}")

        has_warning = meta.get("has_warning", False)
        if has_warning:
            lines.append("Contains: safety warning")

        prefix = " | ".join(lines)
        contextualized_text = f"{prefix}\n{child['content']}"

        contextualized.append({
            **child,
            "content": contextualized_text,
            "original_content": child["content"],  # keep original too
        })

    return contextualized