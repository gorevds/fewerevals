"""Every command and option must explain itself."""

import argparse

import pytest

from fewerevals import cli


def _commands():
    parser = cli.parse()
    (group,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    return group


GROUP = _commands()


def test_every_command_is_listed():
    assert {a.dest for a in GROUP._choices_actions} == set(GROUP.choices)
    assert all(a.help for a in GROUP._choices_actions)
    assert list(GROUP.choices)[:2] == ["run", "compare"]


@pytest.mark.parametrize("name", GROUP.choices)
def test_every_option_is_explained(name, capsys):
    command = GROUP.choices[name]
    missing = [a.dest for a in command._actions if not a.help]
    assert not missing
    with pytest.raises(SystemExit) as stop:
        cli.parse().parse_args([name, "--help"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.startswith("usage: fewerevals " + name)


def test_hidden_options_still_give_a_reason(capsys):
    assert "--mode" not in GROUP.choices["compare"].format_help()
    assert cli.main(["compare", "missing.csv", "--mode", "paired"]) == 2
    assert capsys.readouterr().err
