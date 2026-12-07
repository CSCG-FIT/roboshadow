"""Import explicit source contact laws before any authored geometry remapping."""


def is_collision(model, geom):
    """Whether a source geometry participates in native collision filtering."""
    return bool(model.geom_contype[geom] or model.geom_conaffinity[geom])


def contact_pairs(model, objects, robots):
    """Retain explicit pair laws separately from each geom's material.

    Pair friction has five components and overrides geom mixing. Endpoints
    identify the authored collision part, before Newton assigns shape IDs.
    Unknown endpoints are an import error rather than a dropped override.
    """
    endpoints = {model.geom("table").id: {"body": "table", "collision": 0}}
    for item in objects:
        body = model.body(item["id"]).id
        start, count = model.body_geomadr[body], model.body_geomnum[body]
        geoms = [g for g in range(start, start + count) if is_collision(model, g)]
        if len(geoms) != len(item["collision"]):
            raise ValueError("Object collision order does not match the source")
        for ordinal, geom in enumerate(geoms):
            endpoints[geom] = {"body": item["id"], "collision": ordinal}
    for side, robot in robots.items():
        for link, materials in robot["collision_materials"].items():
            for ordinal, material in enumerate(materials):
                geom = model.geom(material["name"]).id
                if geom in endpoints:
                    raise ValueError(
                        "Source contact geometry is imported more than once"
                    )
                endpoints[geom] = {"body": f"{side}/{link}", "collision": ordinal}
    result = []
    for index in range(model.npair):
        geoms = [int(model.pair_geom1[index]), int(model.pair_geom2[index])]
        if any(geom not in endpoints for geom in geoms):
            raise ValueError(f"Explicit contact pair has an unimported geom: {geoms}")
        result.append(
            {
                "shape0": endpoints[geoms[0]],
                "shape1": endpoints[geoms[1]],
                "condim": int(model.pair_dim[index]),
                "friction": model.pair_friction[index].tolist(),
                "solref": model.pair_solref[index].tolist(),
                "solreffriction": model.pair_solreffriction[index].tolist(),
                "solimp": model.pair_solimp[index].tolist(),
                "margin": float(model.pair_margin[index]),
                "gap": float(model.pair_gap[index]),
            }
        )
    return result
