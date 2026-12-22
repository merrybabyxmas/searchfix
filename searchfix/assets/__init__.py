"""Access installed templates, images and demo data."""

from importlib.resources import files


def resource(path):
    return files(__package__).joinpath(*path.split("/"))
