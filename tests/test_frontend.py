"""Tests del frontend Python de Soma (lexer, parser, codegen C y `soma run`).

Ejecutar:  python3 tests/test_frontend.py
"""
import datetime
import math
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.soma.lexer import tokenize  # noqa: E402
from src.soma.parser import parse_soma  # noqa: E402
from src.soma.vm_codegen import soma_vm_text  # noqa: E402
from src.soma.ast_nodes import NeuronType, SynapseType  # noqa: E402

EXAMPLES = ROOT / "examples"


def read_example(name):
    return (EXAMPLES / name).read_text(encoding="utf-8")


def run_soma_cli(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    with tempfile.TemporaryDirectory(prefix="soma_test_") as tmp:
        result = subprocess.run(
            [sys.executable, "-m", "soma", *args],
            capture_output=True, text=True, cwd=tmp, env=env, timeout=120,
        )
        csv_path = Path(tmp) / "run.csv"
        csv_lines = (
            csv_path.read_text(encoding="utf-8").splitlines()
            if csv_path.exists() else []
        )
    return result, csv_lines


class TestLexer(unittest.TestCase):
    def numbers(self, texto):
        tokens, _, _ = tokenize(texto)
        return tokens

    def test_negative_numbers_keep_sign(self):
        toks = self.numbers("v_rest: -70mV v_thresh: -55.5mV")
        vals = [t.value for t in toks if t.type == "NUMBER"]
        self.assertEqual(vals, [-70.0, -55.5])

    def test_arrow_is_still_arrow(self):
        toks = self.numbers("a -> b")
        self.assertIn("ARROW", [t.type for t in toks])

    def test_keyword_prefixes_are_idents(self):
        toks = self.numbers("synapses neuron1 neurons")
        self.assertEqual([t.type for t in toks], ["IDENT", "IDENT", "IDENT"])
        self.assertEqual([t.value for t in toks],
                         ["synapses", "neuron1", "neurons"])

    def test_units_attached_to_numbers(self):
        toks = self.numbers("tau_m: 20ms i_ext: 250pA r_m: 100MOhm")
        units = [t.value for t in toks if t.type == "UNIT"]
        self.assertEqual(units, ["ms", "pA", "MOhm"])


class TestParser(unittest.TestCase):
    def test_neuron_example_signs_and_launch(self):
        prog = parse_soma(read_example("neuron_example.soma"))
        self.assertEqual(len(prog.neurons), 1)
        n = prog.neurons[0]
        self.assertEqual(n.type, NeuronType.LIF)
        self.assertEqual(n.params["v_rest"], -70.0)
        self.assertEqual(n.params["v_thresh"], -55.0)
        self.assertEqual(n.params["v_reset"], -75.0)
        self.assertEqual(n.params["tau_m"], 20.0)
        self.assertEqual(n.params["i_ext"], 250.0)
        self.assertEqual(prog.launch.duration_ms, 100.0)
        self.assertEqual(prog.launch.dt_ms, 0.1)

    def test_izhikevich_params_and_launch(self):
        prog = parse_soma(read_example("example2_neuron_izhikevich.soma"))
        n = prog.neurons[0]
        self.assertEqual(n.type, NeuronType.IZHIKEVICH)
        self.assertEqual(n.params["a"], 0.02)
        self.assertEqual(n.params["b"], 0.2)
        self.assertEqual(n.params["c"], -65.0)
        self.assertEqual(n.params["d"], 8.0)
        self.assertEqual(n.params["v0"], -70.0)
        self.assertEqual(n.params["i_ext"], 10.0)
        # El launch no debe caer a los defaults (100/0.1).
        self.assertEqual(prog.launch.duration_ms, 200.0)
        self.assertEqual(prog.launch.dt_ms, 0.1)

    def test_two_basic(self):
        prog = parse_soma(read_example("example3_two_basic.soma"))
        self.assertEqual(len(prog.neurons), 2)
        self.assertEqual(prog.neurons[0].params["i_ext"], 250.0)
        self.assertEqual(prog.neurons[1].params["i_ext"], 0.0)
        self.assertEqual(len(prog.synapses), 1)
        syn = prog.synapses[0]
        self.assertEqual(syn.kind, SynapseType.BASIC)
        self.assertEqual(syn.params["delay"], 5.0)
        self.assertEqual(syn.params["conductance"], 1000.0)
        self.assertEqual(syn.params["reversal"], 0.0)

    def test_two_chemical(self):
        prog = parse_soma(read_example("example4_two_chemical.soma"))
        syn = prog.synapses[0]
        self.assertEqual(syn.kind, SynapseType.CHEMICAL)
        self.assertEqual(syn.params["tau_rise"], 0.5)
        self.assertEqual(syn.params["tau_decay"], 10.0)

    def test_synapse_inhibitory_params(self):
        prog = parse_soma(
            "synapse chemical { inhibitory_fraction: 0.5 "
            "inhibitory_reversal: -80mV inhibitory_conductance: 150nS "
            "inhibitory_delay: 2ms inhibitory_tau_rise: 0.3ms "
            "inhibitory_tau_decay: 3ms }"
        )
        syn = prog.synapses[0]
        self.assertEqual(syn.kind, SynapseType.CHEMICAL)
        self.assertEqual(syn.params["inhibitory_fraction"], 0.5)
        self.assertEqual(syn.params["inhibitory_reversal"], -80.0)
        self.assertEqual(syn.params["inhibitory_conductance"], 150.0)
        self.assertEqual(syn.params["inhibitory_delay"], 2.0)
        self.assertEqual(syn.params["inhibitory_tau_rise"], 0.3)
        self.assertEqual(syn.params["inhibitory_tau_decay"], 3.0)

    def test_network_parses(self):
        prog = parse_soma(read_example("example5_network.soma"))
        self.assertEqual(len(prog.neurons), 3)
        self.assertEqual(len(prog.networks), 1)


class TestSomaRun(unittest.TestCase):
    def test_run_neuron_example(self):
        result, lines = run_soma_cli("run", str(EXAMPLES / "neuron_example.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(lines[0], "time_ms,v_mv,spike")
        self.assertEqual(lines[1], "0.000000,-70.000000,0")
        # r_m=10 MOhm con i_ext=250 pA no alcanza el umbral: 0 spikes.
        spikes = [l for l in lines[1:] if l.endswith(",1")]
        self.assertEqual(spikes, [])

    def test_run_example1_lif_spikes(self):
        result, lines = run_soma_cli("run", str(EXAMPLES / "example1_neuron.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("LIF: 4 spikes", result.stdout)
        spike_times = [l.split(",")[0] for l in lines[1:] if l.endswith(",1")]
        self.assertEqual(len(spike_times), 4)
        self.assertEqual(spike_times[0], "18.300000")

    def test_run_example2_izhikevich_spikes(self):
        result, lines = run_soma_cli(
            "run", str(EXAMPLES / "example2_neuron_izhikevich.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Izhikevich: 5 spikes", result.stdout)
        spikes = [l for l in lines[1:] if l.endswith(",1")]
        self.assertEqual(len(spikes), 5)

    def test_run_example3_basic_pair(self):
        result, lines = run_soma_cli(
            "run", str(EXAMPLES / "example3_two_basic.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("pre 4 spikes, post 4 spikes", result.stdout)
        first_pre = next(l.split(",")[0] for l in lines[1:]
                         if l.split(",")[4] == "1")
        first_post = next(l.split(",")[0] for l in lines[1:]
                          if l.split(",")[5] == "1")
        self.assertGreaterEqual(float(first_post) - float(first_pre), 4.999)

    def test_run_example4_chemical_pair_delay(self):
        result, lines = run_soma_cli(
            "run", str(EXAMPLES / "example4_two_chemical.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        first_pre = float(next(l.split(",")[0] for l in lines[1:]
                               if l.split(",")[4] == "1"))
        first_post = float(next(l.split(",")[0] for l in lines[1:]
                                if l.split(",")[5] == "1"))
        # Con delay=5ms el post no puede disparar antes de ~pre+delay.
        self.assertGreaterEqual(first_post, first_pre + 5.0 * 0.9)

    def test_dimensional_analysis_rejects_wrong_units(self):
        from src.soma.parser import SyntaxError as SomaSyntaxError

        with self.assertRaises(SomaSyntaxError):
            parse_soma("neuron LIF { tau_m: 20mV }")
        with self.assertRaises(SomaSyntaxError):
            parse_soma("neuron LIF { i_ext: 250ms }")

    def test_launch_fields(self):
        prog = parse_soma(
            "launch { duration 50 dt 0.05 solver euler mode spikes "
            "inject 120pA }"
        )
        self.assertEqual(prog.launch.duration_ms, 50.0)
        self.assertEqual(prog.launch.dt_ms, 0.05)
        self.assertEqual(prog.launch.solver, "euler")
        self.assertEqual(prog.launch.mode, "spikes")
        self.assertEqual(prog.launch.inject_pa, 120.0)

    def test_run_new_models_c_path(self):
        for name in ("example_adex.soma", "example_hh.soma",
                     "example_multi.soma"):
            result, lines = run_soma_cli("run", str(EXAMPLES / name))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            spikes = [l for l in lines[1:] if l.endswith(",1")]
            self.assertGreater(len(spikes), 0, name)

    def test_vmrun_new_models_match_c_counts(self):
        # AdEx/HH/Multi ya corren en la VM: mismo conteo que la via C.
        expected = {
            "example_adex.soma": "2",
            "example_hh.soma": "14",  # ~70 Hz con cualquier dt
            "example_multi.soma": "2",
        }
        for name, count in expected.items():
            c_result, c_lines = run_soma_cli("run", str(EXAMPLES / name))
            self.assertEqual(c_result.returncode, 0,
                             c_result.stdout + c_result.stderr)
            c_spikes = len([l for l in c_lines[1:] if l.endswith(",1")])
            self.assertEqual(c_spikes, int(count), name)
            vm_result, _ = run_soma_cli("vmrun", str(EXAMPLES / name))
            self.assertEqual(vm_result.returncode, 0,
                             vm_result.stdout + vm_result.stderr)
            self.assertEqual(vm_result.stdout.strip(), count, name)

    def test_solver_rk4_single_lif_and_rejection_elsewhere(self):
        # RK4 verdadero en neurona unica LIF: mismos 4 spikes.
        text = read_example("example1_neuron.soma").replace(
            "dt 0.1", "dt 0.1 solver rk4")
        with tempfile.NamedTemporaryFile(
                "w", suffix=".soma", delete=False, encoding="utf-8") as f:
            f.write(text)
            path = f.name
        try:
            result, lines = run_soma_cli("run", path)
        finally:
            Path(path).unlink(missing_ok=True)
        self.assertEqual(result.returncode, 0,
                         result.stdout + result.stderr)
        self.assertIn("LIF: 4 spikes", result.stdout)
        # Midpoint en un par: corre con corriente congelada por paso.
        text2 = read_example("example3_two_basic.soma").replace(
            "dt 0.1", "dt 0.1 solver midpoint")
        with tempfile.NamedTemporaryFile(
                "w", suffix=".soma", delete=False, encoding="utf-8") as f:
            f.write(text2)
            path2 = f.name
        try:
            result2, _ = run_soma_cli("run", path2)
        finally:
            Path(path2).unlink(missing_ok=True)
        self.assertEqual(result2.returncode, 0,
                         result2.stdout + result2.stderr)
        self.assertIn("pre 4 spikes, post 4 spikes", result2.stdout)

    def test_run_with_body_is_rejected_in_c_path(self):
        result, _ = run_soma_cli("run", str(EXAMPLES / "vm_body_demo.soma"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("via VM", result.stdout + result.stderr)

    def test_run_network_example(self):
        result, lines = run_soma_cli(
            "run", str(EXAMPLES / "example5_network.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("network:", result.stdout)
        self.assertIn("3 neuronas, 6 sinapsis", result.stdout)
        self.assertEqual(lines[0], "time_ms,neuron")
        self.assertGreater(len(lines), 1)
        for row in lines[1:]:
            t, neuron = row.split(",")
            self.assertGreaterEqual(float(t), 0.0)
            self.assertIn(int(neuron), (0, 1, 2))

    def test_check_command(self):
        result, _ = run_soma_cli(
            "check", str(EXAMPLES / "example3_two_basic.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("OK: 2 neurona(s), 1 sinapsis", result.stdout)

    def test_run_missing_file(self):
        result, _ = run_soma_cli("run", "/no/existe.soma")
        self.assertEqual(result.returncode, 1)


class TestVmCodegen(unittest.TestCase):
    def test_single_lif_compiles(self):
        from src.soma.vm_codegen import soma_vm_text

        text = soma_vm_text(read_example("example1_neuron.soma"))
        self.assertIn("NEW_NEURON", text)
        self.assertIn("TICK", text)
        self.assertTrue(text.rstrip().endswith("HALT"))

    def test_nondefault_params_compile_and_run(self):
        from src.soma.vm_codegen import soma_vm_text

        # neuron_example tiene r_m=10: compila con NEW_NEURON_PARAMS y
        # no alcanza el umbral (0 spikes), igual que en la via C.
        text = soma_vm_text(read_example("neuron_example.soma"))
        self.assertIn("NEW_NEURON_PARAMS", text)
        result, _ = run_soma_cli("vmrun", str(EXAMPLES / "neuron_example.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip().splitlines(), ["0"])

    def test_vmrun_izhikevich_and_basic_pair(self):
        result, _ = run_soma_cli(
            "vmrun", str(EXAMPLES / "example2_neuron_izhikevich.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip().splitlines(), ["5"])
        result, _ = run_soma_cli(
            "vmrun", str(EXAMPLES / "example3_two_basic.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip().splitlines(), ["4", "4"])

    def test_vmrun_example1(self):
        result, _ = run_soma_cli("vmrun", str(EXAMPLES / "example1_neuron.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip().splitlines(), ["4"])

    def test_body_statements_parse_and_compile(self):
        from src.soma.vm_codegen import soma_vm_text

        prog = parse_soma(read_example("vm_body_demo.soma"))
        kinds = [s.kind for s in prog.body]
        self.assertEqual(
            kinds,
            ["pensar", "spikes", "recordar", "recuperar",
             "abrir_sesion", "en_transaccion", "cerrar_sesion", "guardar"],
        )
        self.assertEqual(prog.body[2].text, "gato negro")
        self.assertEqual(prog.body[2].value, 0.9)
        self.assertEqual(prog.body[5].block[0].kind, "recordar")

        text = soma_vm_text(read_example("vm_body_demo.soma"))
        for op in ("TICK", "SPIKES", "MEM_STORE", "MEM_RECALL",
                   "SESSION_OPEN", "TX_BEGIN", "TX_COMMIT",
                   "SESSION_CLOSE", "SNAPSHOT_SAVE"):
            self.assertIn(op, text)

    def test_vmrun_body_demo(self):
        result, _ = run_soma_cli("vmrun", str(EXAMPLES / "vm_body_demo.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip().splitlines(), ["4", "0.9"])

    def test_hybrid_and_replay_statements(self):
        from src.soma.vm_codegen import soma_vm_text

        prog = parse_soma(
            "neuron LIF { i_ext: 250pA }\n"
            'recuperar_hibrido "gato" limite = 3\n'
            "replay\n"
        )
        self.assertEqual([s.kind for s in prog.body],
                         ["recuperar_hibrido", "replay"])
        self.assertEqual(prog.body[0].value2, 3.0)
        text = soma_vm_text(
            "neuron LIF { i_ext: 250pA }\n"
            'recuperar_hibrido "gato" limite = 3\n'
            "replay\n"
        )
        self.assertIn('MEM_RECALL_HYBRID "gato" 3.0', text)
        self.assertIn("MEM_REPLAY", text)

    def test_replay_sample_limit_parses_and_compiles(self):
        from src.soma.vm_codegen import soma_vm_text

        prog = parse_soma(
            "neuron LIF { i_ext: 250pA }\nreplay limite = 3\n")
        self.assertEqual(len(prog.body), 1)
        self.assertEqual(prog.body[0].kind, "replay")
        self.assertEqual(prog.body[0].value, 3.0)
        text = soma_vm_text(
            "neuron LIF { i_ext: 250pA }\nreplay limite = 3\n")
        self.assertIn("MEM_REPLAY 3.0", text)

    def test_recordar_como_tipo_parses_and_compiles(self):
        from src.soma.vm_codegen import soma_vm_text
        from src.soma.parser import SyntaxError as SomaSyntaxError

        prog = parse_soma(
            "neuron LIF { i_ext: 250pA }\n"
            'recordar "clave" como procedimental saliencia = 0.8\n')
        self.assertEqual(prog.body[0].tipo, "procedimental")
        self.assertEqual(prog.body[0].value, 0.8)
        text = soma_vm_text(
            "neuron LIF { i_ext: 250pA }\n"
            'recordar "clave" como procedimental saliencia = 0.8\n')
        self.assertIn('MEM_STORE "clave" 2.0', text)
        # Sin "como" sigue compilando el MEM_STORE clasico.
        text2 = soma_vm_text(
            "neuron LIF { i_ext: 250pA }\nrecordar \"clave\"\n")
        self.assertIn('MEM_STORE "clave"', text2)
        self.assertNotIn('MEM_STORE "clave" 0.0', text2)
        with self.assertRaises(SomaSyntaxError):
            parse_soma(
                "neuron LIF { i_ext: 250pA }\n"
                'recordar "clave" como inventado\n')

    def test_vmrun_external_embedder_semantic_match(self):
        # Embedder externo del operador (SOMA_EMBED_CMD): mapea
        # gato/felino al mismo eje -> la consulta "felino" casa con el
        # documento "gato duerme" con coseno 1 (score 0.7 sin hit).
        script = (
            "import sys\n"
            "text = sys.stdin.read().lower()\n"
            "v = [0.0] * 64\n"
            "if any(w in text for w in ('gato', 'felino')):\n"
            "    v[0] = 1.0\n"
            "if any(w in text for w in ('perro', 'can')):\n"
            "    v[1] = 1.0\n"
            "if v[0] == 0 and v[1] == 0:\n"
            "    v[2] = 1.0\n"
            "print(' '.join(repr(x) for x in v))\n"
        )
        with tempfile.NamedTemporaryFile(
                "w", suffix=".py", delete=False) as f:
            f.write(script)
            script_path = f.name
        prog = ("neuron LIF { i_ext: 250pA }\n"
                'recordar "gato duerme" saliencia = 0.9\n'
                'recuperar_hibrido "felino" limite = 1\n')
        old = os.environ.get("SOMA_EMBED_CMD")
        try:
            os.environ["SOMA_EMBED_CMD"] = f"{sys.executable} {script_path}"
            result, _ = self._run_text("vmrun", prog)
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertEqual(result.stdout.strip().splitlines(),
                             ["0.7", "1"])
            # Comando inexistente: cae al hashing interno sin romper.
            os.environ["SOMA_EMBED_CMD"] = "/nonexistent-xyz-embed"
            result2, _ = self._run_text("vmrun", prog)
            self.assertEqual(result2.returncode, 0,
                             result2.stdout + result2.stderr)
            self.assertGreaterEqual(
                float(result2.stdout.strip().splitlines()[0]), 0.0)
        finally:
            Path(script_path).unlink(missing_ok=True)
            if old is None:
                os.environ.pop("SOMA_EMBED_CMD", None)
            else:
                os.environ["SOMA_EMBED_CMD"] = old

    def test_vmrun_network_matches_c_path(self):
        # La VM replica la generacion de sim_run_network (semilla 1):
        # mismos conteos por neurona que `soma run` (9/9/18, total 36).
        result, _ = run_soma_cli(
            "vmrun", str(EXAMPLES / "example5_network.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip().splitlines(), ["9", "9", "18"])

    def _run_text(self, mode, text):
        with tempfile.NamedTemporaryFile(
                "w", suffix=".soma", delete=False, encoding="utf-8") as f:
            f.write(text)
            path = f.name
        try:
            return run_soma_cli(mode, path)
        finally:
            Path(path).unlink(missing_ok=True)

    @staticmethod
    def _network_text(topology="random", topo_param=0.0, n=8, extra=""):
        neuron = ("neuron LIF { tau_m: 20ms, v_rest: -70mV, "
                  "v_thresh: -55mV, v_reset: -75mV, r_m: 100MOhm, "
                  "i_ext: 250pA }")
        names = ", ".join(f"neuron{i + 1}" for i in range(n))
        return (
            "\n".join([neuron] * n)
            + "\nsynapse chemical { delay: 5ms, conductance: 50nS, "
              "reversal: 0mV, tau_rise: 0.5ms, tau_decay: 5ms, "
              f"connect_prob: 0.5, topology: {topology}, "
              f"topo_param: {topo_param} {extra} }}\n"
            + f"network default {{ neurons [{names}] "
              "synapses [synapse1] }\n"
            + "launch { duration 100 dt 0.1 }\n"
        )

    def _assert_c_vm_network_equal(self, text, n=8):
        c_result, c_lines = self._run_text("run", text)
        self.assertEqual(c_result.returncode, 0,
                         c_result.stdout + c_result.stderr)
        c_counts = [0] * n
        for row in c_lines[1:]:
            _t, neuron = row.split(",")
            c_counts[int(neuron)] += 1
        vm_result, _ = self._run_text("vmrun", text)
        self.assertEqual(vm_result.returncode, 0,
                         vm_result.stdout + vm_result.stderr)
        vm_counts = [int(x)
                     for x in vm_result.stdout.strip().splitlines()]
        self.assertEqual(vm_counts, c_counts)
        self.assertEqual(sum(vm_counts),
                         int(c_result.stdout.split()[-2]))

    def test_vmrun_network_topologies_match_c(self):
        # Las 5 topologias: la VM genera exactamente la misma red que
        # sim_run_network (mismos conteos por neurona, no solo totales).
        cases = [
            ("random", 0.0),
            ("spatial", 0.1),
            ("layered", 4),
            ("smallworld", 0.1),
            ("scalefree", 2),
        ]
        for topology, param in cases:
            with self.subTest(topology=topology):
                self._assert_c_vm_network_equal(
                    self._network_text(topology, param))

    def test_vmrun_network_dynamics_match_c(self):
        # Triplet y poda+homeostasis: dinamicas nuevas de la VM con los
        # mismos conteos que la via C en la misma red.
        self._assert_c_vm_network_equal(
            self._network_text("random", 0.0, extra="plasticity: triplet"))
        self._assert_c_vm_network_equal(
            self._network_text(
                "random", 0.0,
                extra="plasticity: bcm"))
        self._assert_c_vm_network_equal(
            self._network_text(
                "random", 0.0,
                extra=("homeo_target_hz: 10 homeo_eta: 0.5 "
                       "homeo_tau: 1000 prune_period: 100 "
                       "prune_w_threshold: 0.6")))

    def test_vmrun_unknown_topology_rejected(self):
        from src.soma.vm_codegen import soma_vm_text

        with self.assertRaises(ValueError) as ctx:
            soma_vm_text(self._network_text("bogus", 0.0))
        self.assertIn("topology", str(ctx.exception))

    def test_vmrun_variable_dt(self):
        text = read_example("example1_neuron.soma").replace(
            "dt 0.1", "dt 0.05")
        from src.soma.vm_codegen import soma_vm_text

        self.assertIn("SET_DT", soma_vm_text(text))
        vm_result, _ = self._run_text("vmrun", text)
        self.assertEqual(vm_result.returncode, 0,
                         vm_result.stdout + vm_result.stderr)
        c_result, c_lines = self._run_text("run", text)
        self.assertEqual(c_result.returncode, 0,
                         c_result.stdout + c_result.stderr)
        c_spikes = len([l for l in c_lines[1:] if l.endswith(",1")])
        self.assertEqual(vm_result.stdout.strip(), str(c_spikes))

    def test_launch_record_single_trace_both_paths(self):
        text = read_example("example1_neuron.soma").replace(
            "dt 0.1", "dt 0.1 record 0")
        prog = parse_soma(text)
        self.assertEqual(prog.launch.record, 0)
        # Via C: traza completa con spike (record manda sobre spikes).
        c_result, c_lines = self._run_text("run", text)
        self.assertEqual(c_result.returncode, 0,
                         c_result.stdout + c_result.stderr)
        self.assertEqual(c_lines[0], "time_ms,v_mv,spike")
        self.assertEqual(
            len([l for l in c_lines[1:] if l.endswith(",1")]), 4)
        # Via VM: RECORD_TICK imprime time_ms,v_mv sin fila inicial;
        # en el primer spike (18.3 ms) el voltaje es el reset (-75).
        vm_result, _ = self._run_text("vmrun", text)
        self.assertEqual(vm_result.returncode, 0,
                         vm_result.stdout + vm_result.stderr)
        vm_lines = vm_result.stdout.strip().splitlines()
        self.assertEqual(vm_lines[0], "time_ms,v_mv")
        self.assertEqual(len(vm_lines), 1 + 1000)
        self.assertEqual(vm_lines[183], "18.300000,-75.000000")

    def test_launch_record_network_matches_c_exactly(self):
        text = self._network_text("random", 0.0).replace(
            "launch { duration 100 dt 0.1 }",
            "launch { duration 100 dt 0.1 record 1 }")
        c_result, c_lines = self._run_text("run", text)
        self.assertEqual(c_result.returncode, 0,
                         c_result.stdout + c_result.stderr)
        self.assertEqual(c_lines[0], "time_ms,v_mv")
        vm_result, _ = self._run_text("vmrun", text)
        self.assertEqual(vm_result.returncode, 0,
                         vm_result.stdout + vm_result.stderr)
        self.assertEqual(vm_result.stdout.strip().splitlines(), c_lines)

    def test_launch_record_invalid_rejected_both_paths(self):
        text = read_example("example1_neuron.soma").replace(
            "dt 0.1", "dt 0.1 record 5")
        for mode in ("run", "vmrun"):
            result, _ = self._run_text(mode, text)
            self.assertEqual(result.returncode, 1, mode)
            self.assertIn("record", result.stdout + result.stderr)

    def test_network_noise_params_c_path_and_vm_rejection(self):
        text = self._network_text(
            "random", 0.0,
            extra=("noise_sigma: 150 corr_noise_frac: 0.5 "
                   "adapt_step: 25 adapt_tau: 80"))
        c_result, c_lines = self._run_text("run", text)
        self.assertEqual(c_result.returncode, 0,
                         c_result.stdout + c_result.stderr)
        self.assertGreater(len(c_lines), 1)
        vm_result, _ = self._run_text("vmrun", text)
        self.assertEqual(vm_result.returncode, 1)
        self.assertIn("no soportados en VM", vm_result.stdout + vm_result.stderr)

    def test_network_event_driven_c_path_and_vm_rejection(self):
        text = self._network_text("random", 0.0, extra="event_driven: 1")
        c_result, c_lines = self._run_text("run", text)
        self.assertEqual(c_result.returncode, 0,
                         c_result.stdout + c_result.stderr)
        self.assertGreater(len(c_lines), 1)
        vm_result, _ = self._run_text("vmrun", text)
        self.assertEqual(vm_result.returncode, 1)
        self.assertIn("event_driven no soportado en VM",
                      vm_result.stdout + vm_result.stderr)

    def test_vmrun_example4_chemical_pair(self):
        result, _ = run_soma_cli(
            "vmrun", str(EXAMPLES / "example4_two_chemical.soma"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        post_spikes, pre_spikes = result.stdout.strip().splitlines()
        self.assertEqual(pre_spikes, "4")
        self.assertGreater(int(post_spikes), 0)


class TestBodyControlBase(unittest.TestCase):
    """Utilidades para ejecutar cuerpos `.soma` por la via VM."""

    HEAD = "neuron LIF { i_ext: 250pA }\nlaunch { dt 0.1 }\n"

    def run_body(self, body, stdin="", db=False):
        with tempfile.TemporaryDirectory(prefix="soma_body_") as tmp:
            path = Path(tmp) / "p.soma"
            path.write_text(self.HEAD + body, encoding="utf-8")
            args = [sys.executable, "-m", "src.soma", "vmrun", str(path)]
            if db:
                args.append(str(Path(tmp) / "b.db"))
            return subprocess.run(args, capture_output=True, text=True,
                                  input=stdin, cwd=ROOT, timeout=120)

    def assertPrints(self, body, expected, expect_error=None, **kw):
        r = self.run_body(body, **kw)
        if expect_error is not None:
            self.assertNotEqual(r.returncode, 0, body)
            self.assertIn(expect_error, r.stdout + r.stderr)
            return
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual([float(x) for x in r.stdout.split()], expected, body)

    def assertRejected(self, body, message):
        with self.assertRaises(Exception) as ctx:
            parse_soma(self.HEAD + body)
        self.assertIn(message, str(ctx.exception))
        self.assertRegex(str(ctx.exception), r"l[1-9]\d*:c\d+")


class TestBodyControl(TestBodyControlBase):
    """Variables, expresiones y control de flujo del cuerpo (via VM)."""

    def test_expressions(self):
        cases = {
            "1 + 2 * 3": 7, "(1 + 2) * 3": 9, "10 - 2 - 3": 5,
            "5 -2": 3, "5-2": 3, "5 - -2": 7, "5 -2*2": 1, "2 * -3": -6,
            "-2 ** 2": -4, "2 ** 3 ** 2": 512, "2 ** -1": 0.5,
            "7 % 4": 3, "9 / 2": 4.5, "-(3)": -3,
            "1 < 2 == verdadero": 1, "3 <= 2": 0, "3 != 2": 1,
            "no 0": 1, "no falso y 0": 0, "1 o 0 y 0": 1, "0 o 5": 1,
            "2 y 3": 1, "max(2, min(9, 4))": 4, "abs(-3) + sqrt(16)": 7,
        }
        body = "\n".join(f"imprimir({e})" for e in cases)
        self.assertPrints(body, [float(v) for v in cases.values()])

    def test_minus_glued_to_variable(self):
        self.assertPrints("x = 5\nimprimir(x-1, x -1, x - 1, -x)",
                          [4, 4, 4, -5])

    def test_short_circuit_skips_right_side(self):
        # spikes(9) fallaria por indice fuera de rango si se evaluara.
        self.assertPrints(
            "imprimir(0 y spikes(9))\nimprimir(1 o spikes(9))", [0, 1])

    def test_if_else_chain(self):
        self.assertPrints("""
para i en rango(3) {
    si i == 0 { imprimir(10) } sino si i == 1 { imprimir(11) }
    sino { imprimir(12) }
}
si 0 { imprimir(99) }
imprimir(1)""", [10, 11, 12, 1])

    def test_while_and_comments(self):
        self.assertPrints("""
# imprimir(99)
var n = 3  # cuenta atras
mientras n > 0 { imprimir(n) n = n - 1 }
mientras falso { imprimir(99) }""", [3, 2, 1])

    def test_for_ranges(self):
        self.assertPrints("para i en rango(2, 5) { imprimir(i) }", [2, 3, 4])
        self.assertPrints("para i en rango(5, 0, -2) { imprimir(i) }",
                          [5, 3, 1])
        self.assertPrints("para i en rango(0) { imprimir(i) }\nimprimir(7)",
                          [7])
        # Anidados, y reasignar la variable no altera las vueltas.
        self.assertPrints("""
para i en rango(2) {
    para j en rango(2) { imprimir(i * 10 + j) j = 50 }
}""", [0, 1, 10, 11])

    def test_loop_matches_single_tick(self):
        one = self.run_body("pensar 1000\nimprimir(spikes(0), voltaje(0))")
        many = self.run_body("para i en rango(1000) { pensar 1 }\n"
                             "imprimir(spikes(0), voltaje(0))")
        self.assertEqual(one.returncode, 0, one.stderr)
        self.assertEqual(one.stdout, many.stdout)
        self.assertEqual(one.stdout.split()[0], "4")

    def test_statements_keep_stack_balanced(self):
        # La pila de la VM tiene 256 huecos: un resto por vuelta desborda.
        r = self.run_body("""
para i en rango(300) {
    excitar 0 con 0
    si i % 2 { pensar 1 } sino { x = i }
    en_transaccion { recordar "a" como semantica saliencia = i / 300 }
    recuperar "a"
    recuperar "a" limite = 1
    recuperar_hibrido "a" limite = 1
    replay
    consolidar
    olvidar 999999
    guardar "b"
    cargar "b"
    abrir_sesion "b"
    cerrar_sesion
}
imprimir(12345)""", db=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split()[-1], "12345")

    def test_memory_and_input_in_expressions(self):
        self.assertPrints("""
n = leer_entrada()
recordar "dato" saliencia = n / 10
si recuperar("dato") > 0.5 { imprimir(recuperar("dato")) }
imprimir(recuperar("nada"))""", [0.7, -1], stdin="7\n")

    def test_excitar_forms(self):
        for stmt in ("excitar 0 -50", "excitar 0 con -50",
                     "excitar 1 - 1 con -50"):
            body = parse_soma(self.HEAD + stmt).body
            self.assertEqual(len(body), 1, stmt)
            self.assertEqual(body[0].value2, -50.0, stmt)

    def test_errors_have_position(self):
        self.assertRejected("mientra 1 { pensar 1 }", "desconocida: mientra")
        self.assertRejected("imprimir(x)", "variable no definida: x")
        self.assertRejected("x = x + 1", "variable no definida: x")
        self.assertRejected("si = 3", "expresion")
        self.assertRejected("var limite = 3", "reservado")
        # Una unidad no es un nombre: antes decia «sentencia no valida».
        self.assertRejected("s = 1", "reservado): s")
        self.assertRejected("si 1 { ms = 2 }", "reservado): ms")
        self.assertRejected("fn f() { s = 1 retorna 1 }", "reservado): s")
        self.assertRejected("imprimir(foo(1))", "funcion desconocida: foo")
        self.assertRejected("imprimir(min(1))", "min espera 2")
        self.assertRejected("para i en rango(0, 5, 0) { }", "paso de rango")
        self.assertRejected("x = 3 & 2", "desconocida: &")
        self.assertRejected("si 1 { neuron LIF { } }", "dentro de si")
        self.assertRejected('imprimir("hola)', "texto sin cerrar")
        self.assertRejected("x = 1 +\nvar y2 = 3", "expresion")

    def test_truncated_program_is_a_syntax_error(self):
        from src.soma.parser import SyntaxError as SomaSyntaxError
        for body in ("si 1 {", "x =", "imprimir(", "para i", "var",
                     "imprimir(1", "para i en", "excitar 0", "pensar",
                     "excitar", "imprimir", "para i en rango"):
            with self.assertRaises(SomaSyntaxError, msg=body):
                parse_soma(self.HEAD + body)

    def test_too_many_nested_for_rejected(self):
        from src.soma.vm_codegen import soma_vm_text
        body = "para i en rango(1) { " * 17 + "}" * 17
        with self.assertRaises(ValueError):
            soma_vm_text(self.HEAD + body)

    def test_control_flow_rejected_in_c_path(self):
        from src.soma.codegen_c import soma_code
        with self.assertRaises(ValueError):
            soma_code(self.HEAD + "x = 1", output_file=os.devnull)

    def test_learning_demo(self):
        r, _ = run_soma_cli("vmrun", str(EXAMPLES / "vm_aprende_demo.soma"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.split(), ["260", "11"])


class TestFunctions(TestBodyControlBase):
    """fn / retorna en el cuerpo (via VM)."""

    def test_call_return_and_defaults(self):
        self.assertPrints("""
fn resta(a, b: decimal = 1) { retorna a - b }
fn nada() { }
fn vacio(x) { si x { retorna } retorna 5 }
imprimir(resta(10, 4), resta(10), nada(), vacio(1), vacio(0))
imprimir(resta(resta(9, 2), resta(3)) * 2)""", [6, 9, 0, 0, 5, 10])

    def test_named_arguments(self):
        self.assertPrints("""
fn f(a, b = 2, c = 3) { retorna a * 100 + b * 10 + c }
c = 7
fn g() { retorna f(1, c = 9) + c }
imprimir(f(1), f(1, c = 5), f(c = 4, a = 2), f(1, 8, c = 0), g())""",
                          [123, 125, 224, 180, 136])
        for call, message in [
                ("f(b = 1)", "falta el argumento a"),
                ("f(1, a = 2)", "argumento repetido: a"),
                ("f(1, d = 2)", "no tiene el parametro d"),
                ("f(b = 1, 2)", "no puede ir despues de uno con nombre"),
                ("f(1, 2, 3, c = 4)", "argumento repetido: c"),
                ("longitud(x = [])", "no admite argumentos por nombre")]:
            self.assertRejected(
                "fn f(a, b = 2, c = 3) { retorna a }\nimprimir(" + call + ")",
                message)

    def test_declaration_order_does_not_matter(self):
        self.assertPrints("""
imprimir(doble(4))
fn doble(x) { retorna suma(x, x) }
fn suma(a, b) { retorna a + b + extra }
extra = 100""", [], expect_error="variable no definida")
        self.assertPrints("""
extra = 100
imprimir(doble(4))
fn doble(x) { retorna suma(x, x) }
fn suma(a, b) { retorna a + b + extra }""", [108])

    def test_recursion(self):
        self.assertPrints("""
fn fact(n) { si n <= 1 { retorna 1 } retorna n * fact(n - 1) }
fn fib(n) { si n < 2 { retorna n } retorna fib(n - 1) + fib(n - 2) }
fn par(n) { si n == 0 { retorna 1 } retorna impar(n - 1) }
fn impar(n) { si n == 0 { retorna 0 } retorna par(n - 1) }
imprimir(fact(6), fib(12), par(9), par(10))""", [720, 144, 0, 1])

    def test_recursion_limit(self):
        fn = "fn f(n) { si n == 0 { retorna 0 } retorna 1 + f(n - 1) }\n"
        self.assertPrints(fn + "imprimir(f(63))", [63])
        self.assertPrints(fn + "imprimir(f(64))", [],
                          expect_error="profundidad de llamadas excedida")

    def test_locals_do_not_leak(self):
        self.assertPrints("""
i = 7
fn usa(n) {
    i = 0
    para k en rango(n) { i = i + k }
    n = n * 10
    retorna i + n
}
n = 3
imprimir(usa(4), i, n)
para i en rango(2) { usa(5) imprimir(i) }""", [46, 7, 3, 0, 1])

    def test_locals_survive_recursive_call(self):
        self.assertPrints("""
fn f(n) {
    mio = n * 100
    si n > 0 { f(n - 1) }
    retorna mio
}
imprimir(f(3))""", [300])

    def test_return_from_nested_loops(self):
        self.assertPrints("""
fn busca(meta) {
    para i en rango(10) {
        para j en rango(10) { si i * j == meta { retorna i * 100 + j } }
    }
    retorna -1
}
para v en rango(300) { busca(42) }
imprimir(busca(42), busca(97))""", [607, -1])

    def test_return_value_must_be_on_same_line(self):
        self.assertPrints("""
fn f(x) {
    si x { retorna
        imprimir(99)
    }
    retorna 2
}
imprimir(f(1), f(0))""", [0, 2])

    def test_call_statement_discards_value(self):
        self.assertPrints("""
fn f() { imprimir(1) retorna 9 }
para i en rango(300) { abs(i) }
f()
leer_entrada()
imprimir(leer_entrada())""", [1, 6], stdin="5\n6\n")

    def test_functions_with_effects_and_short_circuit(self):
        self.assertPrints("""
fn anota(x) { imprimir(x) retorna x }
imprimir(anota(0) y anota(1))
imprimir(anota(2) o anota(3))
fn guarda(v) { en_transaccion { recordar "k" saliencia = v } retorna recuperar("k") }
imprimir(guarda(0.25))""", [0, 0, 2, 1, 0.25])

    def test_definite_assignment(self):
        ok = [
            "si a { x = 1 } sino { x = 2 } retorna x",
            "si a { retorna 0 } sino { x = 2 } retorna x",
            "si a { x = 1 } sino { retorna 0 } retorna x",
            "si a { x = 1 } sino si a > 1 { x = 2 } sino { retorna 3 } retorna x",
            "x = 0 para i en rango(2) { x = x + i } retorna x",
        ]
        for body in ok:
            parse_soma(self.HEAD + f"fn f(a) {{ {body} }}")
        bad = [
            "si a { x = 1 } retorna x",
            "si a { x = 1 } sino { b = 2 } retorna x",
            "mientras a { x = 1 } retorna x",
            "para i en rango(a) { x = 1 } retorna x",
            "para i en rango(a) { } retorna i",
            "x = x + 1",
        ]
        for body in bad:
            self.assertRejected(f"x = 5 i = 5 fn f(a) {{ {body} }}",
                                "puede no tener valor")

    def test_errors_have_position(self):
        cases = {
            "retorna 1": "dentro de una fn",
            "fn f(a, a) { }": "parametro repetido: a",
            "fn f() { } fn f() { }": "funcion ya definida: f",
            "fn pensar() { }": "nombre de funcion no valido",
            "fn 3() { }": "nombre de funcion no valido",
            "fn f(limite) { }": "reservado",
            "fn f(a: vector) { }": "tipo de parametro no soportado",
            "fn f(a = 1, b) { }": "necesita valor por defecto",
            "x = 1 fn f(a = x) { }": "debe ser una constante",
            "fn f(a b) { }": "se esperaba ','",
            "fn f(a) { } f()": "f espera 1 argumento(s), recibido 0",
            "fn f(a, b = 1) { } f(1, 2, 3)": "de 1 a 2",
            "g(1)": "funcion desconocida: g",
            "fn f() { retorna g() }": "funcion desconocida: g",
            "fn f() { retorna zz }": "variable no definida: zz",
            "fn f() { en_transaccion { retorna 1 } }": "en_transaccion",
            "fn f() { fn g() { } }": "dentro de fn f",
            "si 1 { fn g() { } }": "dentro de si",
            "fn f() { si 1 { }": "falta '}'",
            "fn f() { " + "".join(f"v{i} = 1 " for i in range(33)) + "}":
                "necesita 33 huecos",
        }
        for body, message in cases.items():
            with self.subTest(body=body):
                self.assertRejected(body, message)

    def test_error_position_is_exact(self):
        with self.assertRaises(Exception) as ctx:
            parse_soma("neuron LIF { }\nfn f(a) {\n    retorna a + zz\n}\n")
        self.assertIn("l3:c17", str(ctx.exception))
        with self.assertRaises(Exception) as ctx:
            parse_soma("neuron LIF { }\nfn f(a) { }\nx = 1 + f(1, 2)\n")
        self.assertIn("l3:c9", str(ctx.exception))

    def test_hash_inside_text_is_not_a_comment(self):
        self.assertPrints("""
recordar "tarea #1" saliencia = 0.5  # comentario
imprimir(recuperar("tarea #1"), recuperar("#2"))""", [0.5, -1])

    def test_runtime_errors_have_position(self):
        # HEAD ocupa dos lineas: el cuerpo empieza en la 3.
        cases = {
            "x = 0\nimprimir(1 + 6 / x)": "l4:c16: division por cero",
            "x = 0\nimprimir(6 % x)": "l4:c12: MOD por cero",
            "imprimir(2 *\n  spikes(9))": "l4:c3: indice de neurona",
            "excitar 9 con 1": "l3:c1: indice de neurona",
            "si 0 { z = 1 }\nimprimir(z)": "l4:c10: variable no definida",
            "si 0 { } sino si sqrt(-1) { }": "l3:c18: sqrt de negativo",
            "fn f(n) {\n  retorna 1 / n\n}\nx = 1\nf(x)\nf(x - 1)":
                "l4:c13: division por cero",
            "fn f(n) {\n  retorna f(n + 1)\n}\nf(0)":
                "l4:c11: profundidad de llamadas excedida",
            "para i en rango(3) {\n  pensar -i\n}":
                "l4:c3: TICK con pasos negativos",
            "cerrar_sesion": "l3:c1: ",
        }
        for body, message in cases.items():
            with self.subTest(body=body):
                r = self.run_body(body)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn("error VM " + message, r.stderr)

    def test_cli_help_version_and_unknown_command(self):
        r, _ = run_soma_cli("--help")
        self.assertEqual(r.returncode, 0)
        self.assertIn("vmrun ARCHIVO.soma", r.stdout)
        r, _ = run_soma_cli("--version")
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual((r.returncode, r.stdout), (0, f"soma {version}\n"))
        for args in ((), ("volar",), ("repl",), ("vmrun",)):
            with self.subTest(args=args):
                r, _ = run_soma_cli(*args)
                self.assertEqual(r.returncode, 1)
                self.assertEqual(r.stdout, "")
                self.assertTrue(r.stderr)

    def test_cli_reports_syntax_error_without_traceback(self):
        with tempfile.TemporaryDirectory(prefix="soma_err_") as tmp:
            path = Path(tmp) / "mal.soma"
            path.write_text("neuron LIF { }\nfn f(a) { retorna b }\n",
                            encoding="utf-8")
            for mode in ("check", "run", "vmrun"):
                r, _ = run_soma_cli(mode, str(path))
                self.assertEqual(r.returncode, 1)
                self.assertEqual(
                    r.stderr.strip(),
                    "Error: Sintaxis error l2:c19: variable no definida: b")
                self.assertEqual(r.stdout, "")

    def test_truncated_function_is_a_syntax_error(self):
        from src.soma.parser import SyntaxError as SomaSyntaxError
        text = self.HEAD + "fn f(a, b = 2) { si a { retorna b } retorna 1 }"
        for end in range(len(self.HEAD) + 2, len(text)):
            with self.assertRaises(SomaSyntaxError, msg=text[:end]):
                parse_soma(text[:end])

    def test_max_locals_and_for_fit_in_frame(self):
        names = "".join(f"v{i} = {i} " for i in range(28))
        self.assertPrints(f"""
fn f(a) {{
    {names}
    para v0 en rango(3) {{ a = a + v27 }}
    retorna a
}}
imprimir(f(1))""", [82])

    def test_functions_only_rejected_in_c_path(self):
        from src.soma.codegen_c import soma_code
        with self.assertRaises(ValueError):
            soma_code(self.HEAD + "fn f() { }", output_file=os.devnull)

    def test_functions_demo(self):
        r, _ = run_soma_cli("vmrun", str(EXAMPLES / "vm_funciones_demo.soma"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.split(), ["300.879", "60"])


class TestTextBase(TestBodyControlBase):
    def assertOutput(self, body, lines, stdin="", db=False):
        r = self.run_body(body, stdin=stdin, db=db)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout, "".join(x + "\n" for x in lines))

    def assertFails(self, body, message, stdin=""):
        r = self.run_body(body, stdin=stdin)
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertRegex(r.stderr, r"error VM l\d+:c\d+: ")
        self.assertIn(message, r.stderr)


class TestTexts(TestTextBase):
    """Textos como valores (via VM)."""

    def test_print_concat_and_variables(self):
        self.assertOutput("""
nombre = "Ana"
saludo = "Hola, " + nombre + "."
imprimir(saludo, 3, "")
nombre = 5
imprimir(nombre)""", ["Hola, Ana.", "3", "", "5"])

    def test_escapes_and_special_characters(self):
        self.assertOutput(
            r'imprimir("a\"b", "c\\d", "x\ty", "dos\nlineas", "# no", "\\")'
            "\nimprimir(\"ñ €  fin\") # comentario \"con comillas\"",
            ['a"b', "c\\d", "x\ty", "dos", "lineas", "# no", "\\",
             "ñ €  fin"])

    def test_comparisons_and_truth(self):
        cases = {
            '"a" == "a"': 1, '"a" == "b"': 0, '"a" != "b"': 1,
            '"a" < "b"': 1, '"b" <= "a"': 0, '"abc" > "ab"': 1,
            '"5" == 5': 0, '"5" != 5': 1, '"" == 0': 0,
            'no ""': 1, 'no "x"': 0, '"x" y 2': 1, '"" o ""': 0,
        }
        body = "\n".join(f"imprimir({e})" for e in cases)
        self.assertOutput(body, [str(v) for v in cases.values()])
        self.assertOutput(
            'si "" { imprimir(1) } sino { imprimir(2) }\n'
            't = "aaa" n = 0 mientras t != "" y n < 3 { n = n + 1 }\n'
            "imprimir(n)", ["2", "3"])

    def test_conversions(self):
        self.assertOutput("""
imprimir(texto(3) + "!", texto(2.5), texto(1234567), texto(-0), texto("a"))
imprimir(numero("42") + 1, numero(" -1.5e2 "), numero(7))
imprimir(es_numero("3.5"), es_numero("3x"), es_numero(""), es_numero("nan"),
         es_numero("0x10"), es_numero("inf"), es_numero("1e999"), es_numero(3))
""", ["3!", "2.5", "1234567", "0", "a", "43", "-150", "7",
      "1", "0", "0", "0", "0", "0", "0", "1"])

    def test_text_functions_use_characters(self):
        self.assertOutput("""
imprimir(longitud("ñandú"), longitud(""), longitud("€uro"))
imprimir(minusculas("ÁRBOL Ñu ÜÉ × 3 ß"))
imprimir(contiene("casa azul", "azul"), contiene("casa", "Casa"),
         contiene("casa", ""))""",
                          ["5", "0", "4", "árbol ñu üé × 3 ß", "1", "0", "1"])

    def test_type_errors(self):
        cases = {
            '"tengo " + 3': "sumar un texto y un numero",
            '3 + "a"': "sumar un texto y un numero",
            '"a" - "b"': "se esperaba un numero",
            '"a" * 2': "se esperaba un numero",
            '-"a"': "se esperaba un numero",
            '"a" < 1': "ordenar un texto y un numero",
            'abs("a")': "se esperaba un numero",
            'spikes("0")': "se esperaba un numero",
            'longitud(5)': "se esperaba un texto",
            'contiene("a", 1)': "se esperaba un texto",
            'numero("tres")': "el texto no es un numero",
            'recuperar(1 + 1)': "se esperaba un texto",
        }
        for expr, message in cases.items():
            with self.subTest(expr=expr):
                self.assertFails(f"imprimir({expr})", message)
        for stmt in ('pensar "a"', 'excitar 0 con "a"', 'excitar "0" con 1',
                     'recordar "a" saliencia = "b"', 'olvidar "a"'):
            with self.subTest(stmt=stmt):
                self.assertFails(stmt, "se esperaba un numero")
        self.assertFails("x = 5\nrecordar x", "se esperaba un texto")
        self.assertFails('para i en rango("a") { }', "ordenar un texto")

    def test_syntax_errors(self):
        self.assertRejected('imprimir("hola', "texto sin cerrar")
        self.assertRejected('recordar "hola', "texto sin cerrar")
        self.assertRejected('imprimir("dos\nlineas")', "texto sin cerrar")
        self.assertRejected(r'imprimir("a\qb")', "escape no valido")
        self.assertRejected("recordar 5", "se esperaba un texto")
        self.assertRejected('guardar x', "se esperaba un texto")
        self.assertRejected("fn texto(a) { }", "nombre de funcion no valido")
        self.assertRejected('para i en rango(0, 5, "a") { }', "paso de rango")
        with self.assertRaises(Exception) as ctx:
            parse_soma('neuron LIF { }\nx = "ab\\qc"\n')
        self.assertIn("l2:c8", str(ctx.exception))

    def test_function_names_can_be_variables(self):
        self.assertOutput("""
texto = "a"
numero = 4
imprimir(texto(numero) + texto)""", ["4a"])

    def test_functions_with_texts(self):
        self.assertOutput("""
fn repite(t: texto, n, sep = "-") {
    si n <= 1 { retorna t }
    retorna t + sep + repite(t, n - 1, sep)
}
fn nada() { }
imprimir(repite("ab", 3), repite("x", 2, "\\n"), nada())""",
                          ["ab-ab-ab", "x", "x", "0"])

    def test_reading_texts(self):
        self.assertOutput("""
imprimir("nombre?")
nombre = leer_texto()
edad = leer_entrada()
n = 0
mientras hay_entrada() { linea = leer_texto() n = n + 1 imprimir("[" + linea + "]") }
imprimir(nombre, edad, n)""",
                          ["nombre?", "[]", "[ con espacios ]", "[ñ]",
                           "[ultima]", "Ana María", "30", "4"],
                          stdin="Ana María\r\n30\n\n con espacios \nñ\nultima")
        self.assertFails("x = leer_texto()", "no queda entrada")
        self.assertOutput("imprimir(hay_entrada())", ["0"])

    def test_long_line_is_one_text(self):
        self.assertOutput("imprimir(longitud(leer_texto()), leer_texto())",
                          ["5000", "fin"], stdin="a" * 5000 + "\nfin\n")
        self.assertFails("x = leer_texto()", "demasiado largo",
                         stdin="a" * (2 ** 20 + 1))

    def test_input_cannot_forge_a_text(self):
        # strtod acepta nan(carga); esta imitaria la etiqueta de un texto.
        self.assertOutput('t = "secreto"\nx = leer_entrada()\n'
                          "imprimir(x == t, es_numero(x), x == x)",
                          ["0", "1", "0"], stdin="nan(0x4000000000000)\n")

    def test_memory_with_computed_texts(self):
        self.assertOutput(r"""
clave = "color"
recordar clave + "=" + "azul \"marino\"" como semantica saliencia = 0.8
recordar "linea\npartida" saliencia = 0.4
imprimir(recuperar(clave + "="), recuperar_texto(clave), recuperar_texto("nada"))
imprimir(recuperar_texto("\npart"))
recuperar clave
recuperar clave + "=" limite = 3
si recuperar_texto("nada") == "" { imprimir("vacio") }""",
                          ["0.8", 'color=azul "marino"', "", "linea",
                           "partida", "0.8", "0.8", "1", "vacio"], db=True)

    def test_queries_take_wildcards_literally(self):
        self.assertOutput(r"""
recordar "descuento del 100 por cien" saliencia = 0.5
recordar "exacto 50% aqui" saliencia = 0.7
recordar "ruta c:\\tmp_x" saliencia = 0.9
imprimir(recuperar("100%cien"), recuperar("d_scuento"), recuperar("50%"))
imprimir(recuperar("c:\\tmp_"), recuperar("DESCUENTO"))""",
                          ["-1", "-1", "0.7", "0.9", "0.5"])

    def test_similar_recall_handles_accents_and_operators(self):
        self.assertOutput("""
imprimir("[" + recuperar_similar("algo") + "]")
recordar "una casa azul"
recordar "el ñandú corre"
recordar "pan AND queso OR vino"
imprimir(recuperar_similar("¿y el ÑANDÚ?"))
imprimir(recuperar_similar("NOT queso"))
imprimir(recuperar_similar("casa \\" NEAR( *"))""",
                          ["[]", "el ñandú corre", "pan AND queso OR vino",
                           "una casa azul"])

    def test_very_long_query(self):
        self.assertOutput("""
recordar "aguja"
q = "palabra "
para i en rango(9) { q = q + q }
imprimir(longitud(q), recuperar(q), recuperar_similar("aguja " + q))
para i en rango(7) { q = q + q }
imprimir(longitud(q), recuperar(q))
recordar q + "fin" saliencia = 0.6
imprimir(recuperar(q + "FIN"))
# Muchas palabras distintas: caben todas en la consulta del indice.
v = "" para i en rango(1000) { v = v + " palabro" + texto(i) }
imprimir(recuperar_similar("aguja" + v))""",
                          ["4096", "-1", "aguja", "524288", "-1", "0.6",
                           "aguja"])

    def test_recall_ignores_case_with_accents(self):
        self.assertOutput("""
recordar "El ñandú ÁRBOL corre" saliencia = 0.4
recordar "cumplo un año" saliencia = 0.6
imprimir(recuperar("ÑANDÚ"), recuperar("el Ñandú árbol"),
         recuperar_texto("Árbol"), recuperar("AÑO"))
imprimir(recuperar("ano"), recuperar("nandu"))
recuperar "ÑANDÚ" limite = 5""",
                          ["0.4", "0.4", "El ñandú ÁRBOL corre", "0.6",
                           "-1", "-1", "0.4", "1"])
        # Misma frase con otras mayusculas y sin tildes: mismo vector.
        self.assertOutput('recordar "El Ñandú"\n'
                          'recuperar_hibrido "EL ÑANDÚ" limite = 1\n'
                          'recuperar_hibrido "el nandu" limite = 1',
                          ["1", "1", "0.7", "1"])

    def test_similar_recall_only_returns_related(self):
        frases = ["Me llamo Ana", "mi color favorito es el azul",
                  "tengo dos gatos", "vivo en Cádiz desde 2019",
                  "el coche es rojo", "mi canción preferida es lenta",
                  "soy profesora"]
        casos = {
            "¿cómo me llamo?": "Me llamo Ana",
            "¿Cómo se llama?": "Me llamo Ana",
            "¿CUÁL ES MI COLOR?": "mi color favorito es el azul",
            "¿cómo es mi gato?": "tengo dos gatos",
            "¿qué dije de CADIZ?": "vivo en Cádiz desde 2019",
            "¿canciones?": "mi canción preferida es lenta",
            "¿la cancion?": "mi canción preferida es lenta",
            "¿de qué color es el coche?": "el coche es rojo",
            "¿«gatos»?": "tengo dos gatos",
            "¿quién soy?": "soy profesora",
            "¿qué tiempo hace?": "", "¿cómo es el mar?": "",
            "¿qué pasó en 2018?": "", "¿y en 2019?":
                "vivo en Cádiz desde 2019",
            "": "", "¿?": "", "!!!": "", "😀": "",
        }
        body = "".join(f'recordar "{f}"\n' for f in frases) + "".join(
            f'imprimir("[" + recuperar_similar("{q}") + "]")\n'
            for q in casos)
        r = self.run_body(body)
        self.assertEqual(r.returncode, 0, r.stderr)
        for (q, esperado), linea in zip(casos.items(),
                                        r.stdout.splitlines()):
            with self.subTest(q=q):
                self.assertEqual(linea, f"[{esperado}]")

    def ask(self, phrases, cases):
        """Guarda las frases y comprueba la respuesta a cada pregunta."""
        body = "".join(f'recordar "{p}"\n' for p in phrases) + "".join(
            f'imprimir("[" + recuperar_similar("{q}") + "]")\n'
            for q in cases)
        r = self.run_body(body)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.splitlines()
        self.assertEqual(len(lines), len(cases))
        for (q, expected), line in zip(cases.items(), lines):
            with self.subTest(q=q):
                self.assertEqual(line, f"[{expected}]")

    def test_similar_recall_knows_synonyms(self):
        self.ask(["mi automóvil es rojo", "resido en Cádiz",
                  "el doctor se apellida Ruiz", "mi felino duerme mucho",
                  "adquirí una guitarra", "mi padre es de León",
                  "mi celular está roto", "me encanta el chocolate"],
                 {"¿de qué color es el coche?": "mi automóvil es rojo",
                  "¿y los coches?": "mi automóvil es rojo",
                  "¿dónde vivo?": "resido en Cádiz",
                  "¿quién es mi médica?": "el doctor se apellida Ruiz",
                  "háblame de mi gato": "mi felino duerme mucho",
                  "¿qué me compré?": "adquirí una guitarra",
                  "¿de dónde es papá?": "mi padre es de León",
                  "¿y mi teléfono?": "mi celular está roto",
                  "¿qué me gusta?": "me encanta el chocolate",
                  "¿tengo un barco?": ""})

    def test_similar_recall_tells_words_apart(self):
        self.ask(["la entrada es libre", "mi casa es grande",
                  "el puerto está cerrado", "pagué la cuenta",
                  "me llamo Ana", "trabajo en un banco"],
                 {"¿qué libro leí?": "", "¿y los libros?": "",
                  "¿eran libres?": "la entrada es libre",
                  "¿fue un caso raro?": "", "¿y la puerta?": "",
                  "un cuento": "", "¿me gusta algo?": "",
                  "¿cómo te llamas?": "me llamo Ana",
                  "¿dónde trabajabas?": "trabajo en un banco",
                  "¿y el barco?": ""})

    def test_each_body_sees_only_its_memories(self):
        # Sin sesion se guarda y se busca en el cuerpo "default"; con sesion,
        # en el suyo. Antes las busquedas veian los recuerdos de todos.
        r = self.run_body("""
recordar "el gato de ana es gris"
recordar "un gato blanco"
abrir_sesion "otro"
recordar "el gato de luis es negro"
imprimir("[" + recuperar_texto("gato") + "]", "[" + recuperar_similar("gatos") + "]", recuperar("gris"))
recuperar_hibrido "gato" limite = 5
cerrar_sesion
imprimir("[" + recuperar_texto("gato") + "]", "[" + recuperar_similar("gatos de ana") + "]", recuperar("negro"))
recuperar_hibrido "gato" limite = 5
recordar "el gato de luis es negro"
consolidar
abrir_sesion "otro"
imprimir("[" + recuperar_texto("luis") + "]")
cerrar_sesion""", db=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout.splitlines()
        self.assertEqual(out[:3], ["[el gato de luis es negro]"] * 2 + ["-1"])
        self.assertEqual(out[4], "1")          # un solo candidato: el suyo
        self.assertEqual(out[5:8], ["[un gato blanco]",
                                    "[el gato de ana es gris]", "-1"])
        self.assertEqual(out[10], "2")         # los dos de default
        # consolidar no funde el recuerdo de "otro" con su copia en default.
        self.assertEqual(out[-1], "[el gato de luis es negro]")

    def test_parecido_relates_two_words(self):
        self.assertOutput(
            'imprimir(parecido("coche", "automóvil"), parecido("coche", '
            '"coches"), parecido("libro", "libre"), parecido("perro", "gato"),'
            ' parecido("Hola", "hola"), parecido("rojo", "el auto rojo"))',
            ["0.6", "0.9", "0", "0", "1", "1"])
        # La tilde diacritica hace otra palabra: «cómo» no es «como» de comer.
        self.assertOutput(
            'imprimir(parecido("Cómo", "cómo"), parecido("cómo", "comes"), '
            'parecido("té", "te"), parecido("como", "comes"))',
            ["1", "0", "0", "0.9"])
        self.assertFails('imprimir(parecido("a", 3))', "texto")
        with self.assertRaises(Exception):
            parse_soma(TestBodyControlBase.HEAD + 'imprimir(parecido("a"))')

    def test_similar_recall_prefers_exact_over_synonym(self):
        self.ask(["mi automóvil es azul", "mi coche es rojo",
                  "el auto de Ana es verde"],
                 {"¿mi coche?": "mi coche es rojo",
                  "¿mi automóvil?": "mi automóvil es azul"})

    def test_own_synonyms_file_and_missing_lexicon(self):
        body = ('recordar "la nave zarpa"\n'
                'imprimir("[" + recuperar_similar("cacharro") + "]",'
                '"[" + recuperar_similar("barco") + "]",'
                '"[" + recuperar_similar("naves") + "]")')
        ext = ROOT / "extensions"
        with tempfile.TemporaryDirectory(prefix="soma_lex_") as tmp:
            lex = Path(tmp)
            with unittest.mock.patch.dict(os.environ, SOMA_LEXICO_DIR=tmp):
                # Sin datos: solo plurales y terminaciones.
                self.assertOutput(body, ["[]", "[]", "[la nave zarpa]"])
                shutil.copy(ext / "lexico_es.bin", lex)
                shutil.copy(ext / "sinonimos_es.txt", lex)
                self.assertOutput(body, ["[]"] + ["[la nave zarpa]"] * 2)
                (lex / "sinonimos_extra_es.txt").write_text(
                    "# propio\nCACHARRO nave # fin\n", encoding="utf-8")
                self.assertOutput(body, ["[la nave zarpa]"] * 3)
                # Danado: avisa y sigue sin el.
                data = (ext / "lexico_es.bin").read_bytes()
                for bad in (b"", b"basura", data[:1000],
                            data[:12] + b"\xff" * 4 + data[16:]):
                    (lex / "lexico_es.bin").write_bytes(bad)
                    r = self.run_body(body)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertIn("no es valido", r.stderr)

    def test_similar_recall_prefers_coverage_then_recency(self):
        self.assertOutput("""
recordar "mi comida favorita es la pizza"
recordar "mi color favorito es el azul"
recordar "mi comida es a las dos"
imprimir(recuperar_similar("mi comida favorita"))
recordar "el perro ladra"
recordar "el perro ladra"
consolidar
recordar "gato uno" recordar "gato uno"
imprimir(recuperar_similar("perro"), recuperar_similar("gato"))""",
                          ["mi comida favorita es la pizza",
                           "el perro ladra", "gato uno"])

    def test_similar_recall_with_external_embedder(self):
        # Vectores de dos ejes: zarpas~gato con coseno 0.8; el resto, 0.
        script = (
            "import sys\n"
            "t = sys.stdin.read()\n"
            "v = [0.0] * 64\n"
            "if 'gato' in t: v[0] = 1.0\n"
            "elif 'zarpas' in t: v[0], v[1] = 0.8, 0.6\n"
            "else: v[2 + len(t) % 50] = 1.0\n"
            "print(*v)\n")
        body = ('recordar "un gato"\nrecordar "la mesa verde"\n'
                'imprimir("[" + recuperar_similar("zarpas") + "]",\n'
                '"[" + recuperar_similar("avion") + "]",\n'
                'recuperar_similar("mesa"))')
        with tempfile.TemporaryDirectory(prefix="soma_emb_") as tmp:
            path = Path(tmp) / "e.py"
            path.write_text(script)
            base = {"SOMA_EMBED_CMD": f"{sys.executable} {path}"}
            for extra, felino in (({}, "[un gato]"),
                                  ({"SOMA_SIMILAR_MIN": "0.9"}, "[]")):
                with self.subTest(extra=extra), \
                        unittest.mock.patch.dict(os.environ,
                                                 {**base, **extra}):
                    self.assertOutput(body, [felino, "[]", "la mesa verde"])
            asm = Path(tmp) / "p.txt"
            asm.write_text(soma_vm_text("neuron LIF { }\n" + body))
            with unittest.mock.patch.dict(os.environ, base):
                out = self.run_without_vec0(tmp, str(asm))
            self.assertEqual(out, "[un gato]\n[]\nla mesa verde\n")

    def run_without_vec0(self, tmp, *args):
        """Ejecuta la VM donde no encuentra extensions/vec0.so."""
        sim = shutil.copy(ROOT / "build" / "soma_sim", tmp)
        r = subprocess.run([sim, "vm", *args], capture_output=True,
                           text=True, cwd=tmp, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_old_vectors_are_recomputed_once(self):
        vec0 = ROOT / "extensions" / "vec0.so"

        def vectors(db):
            con = sqlite3.connect(db)
            try:
                rows = [con.execute("SELECT vec FROM engram_vectors "
                                    "ORDER BY engram_id").fetchall()]
                if vec0.exists():
                    con.enable_load_extension(True)
                    con.load_extension(str(vec0))
                    rows.append(con.execute(
                        "SELECT embedding FROM engram_vec "
                        "ORDER BY rowid").fetchall())
                return rows
            finally:
                con.close()

        with tempfile.TemporaryDirectory(prefix="soma_mig_") as tmp:
            db = str(Path(tmp) / "m.db")
            src = Path(tmp) / "p.soma"

            def run(body):
                src.write_text("neuron LIF { }\n" + body, encoding="utf-8")
                r = subprocess.run(
                    [sys.executable, "-m", "src.soma", "vmrun", str(src), db],
                    capture_output=True, text=True, cwd=ROOT, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)

            run('recordar "el ñandú"\nrecordar "Gato"\n')
            good = vectors(db)
            self.assertEqual(len(set(map(str, good))), 1)
            # Deja la base como la version anterior, con otros vectores.
            con = sqlite3.connect(db)
            junk = struct.pack("64f", *([1.0] + [0.0] * 63))
            con.execute("UPDATE engram_vectors SET vec=?", (junk,))
            con.execute("UPDATE embed_meta SET value='2'")
            con.commit()
            if vec0.exists():
                con.enable_load_extension(True)
                con.load_extension(str(vec0))
                con.execute("UPDATE engram_vec SET embedding=?", (junk,))
                con.commit()
            con.close()
            self.assertNotEqual(vectors(db), good)
            # Primera apertura sin la extension; la segunda rehace vec0.
            asm = Path(tmp) / "nada.txt"
            asm.write_text("HALT\n")
            self.run_without_vec0(tmp, str(asm), db)
            self.assertEqual(vectors(db)[0], good[0])
            run("imprimir(1)\n")
            self.assertEqual(vectors(db), good)

    def test_garbage_is_collected(self):
        # ~400 MB de textos temporales: sin recolector pasa de 64 MiB.
        self.assertOutput("""
base = "0123456789"
para i en rango(12) { base = base + base }
vivo = "sigo aqui"
fn largo(t) { u = t + t retorna longitud(u) }
total = 0
para i en rango(5000) { total = total + largo(base) }
imprimir(total, vivo)""", ["4.096e+08", "sigo aqui"])

    def test_text_limits(self):
        self.assertFails('t = "ab"\nmientras 1 { t = t + t }',
                         "texto demasiado largo")

    def test_texts_survive_snapshot_and_transactions(self):
        self.assertOutput("""
t = "a" + "b"
guardar "c"
cargar "c"
en_transaccion { recordar t + "c" saliencia = 1 }
imprimir(recuperar_texto("abc"), t)""", ["abc", "ab"], db=True)

    def test_script_does_not_take_the_program_input(self):
        # Por un tubo y sin leer antes: nada queda en el bufer del padre,
        # asi que un hijo que heredara la entrada se llevaria la linea.
        with tempfile.TemporaryDirectory(prefix="soma_scr_") as tmp:
            db = str(Path(tmp) / "s.db")
            asm = Path(tmp) / "lee.txt"
            asm.write_text("INPUT_TEXT\nPRINT\nHALT\n")
            sim = str(ROOT / "build" / "soma_sim")
            subprocess.run([sim, "script-save", db, "lee", str(asm)],
                           check=True, capture_output=True)
            src = Path(tmp) / "p.soma"
            src.write_text('neuron LIF { }\nejecutar "lee"\n'
                           'imprimir("padre " + leer_texto())\n')
            r = subprocess.run(
                [sys.executable, "-m", "src.soma", "vmrun", str(src), db],
                capture_output=True, text=True, input="uno\n", cwd=ROOT,
                timeout=60)
            self.assertEqual(r.stdout, "padre uno\n", r.stderr)
            # Lanzado a mano si puede leer lo que se le pase.
            r = subprocess.run([sim, "script-run", db, "lee"], text=True,
                               capture_output=True, input="dos\n", timeout=60)
            self.assertEqual(r.stdout, "dos\n", r.stderr)

    def test_dialogue_demo_remembers_between_runs(self):
        demo = str(EXAMPLES / "vm_dialogo_demo.soma")
        with tempfile.TemporaryDirectory(prefix="soma_dlg_") as tmp:
            def talk(text):
                r = subprocess.run(
                    [sys.executable, "-m", "src.soma", "vmrun", demo,
                     str(Path(tmp) / "m.db")],
                    capture_output=True, text=True, input=text, cwd=ROOT,
                    timeout=120)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                return r.stdout.splitlines()[1:]
            self.assertEqual(
                talk("¿hola?\nMe llamo Ana\nmi color favorito es el azul\n"
                     "ADIOS\nno leida\n"),
                ["No recuerdo nada sobre eso.",
                 "Guardado con importancia 0.3.",
                 "Guardado con importancia 0.6.", "Hasta luego."])
            self.assertEqual(
                talk("¿cómo me llamo?\n¿qué coche tengo?\n"
                     "¿cuál es mi color?\n"),
                ["Recuerdo esto: Me llamo Ana",
                 "No recuerdo nada sobre eso.",
                 "Recuerdo esto: mi color favorito es el azul",
                 "Hasta luego."])



class TestNulo(TestTextBase):
    """nulo: ningun valor (PUSH_NULL)."""

    def test_semantics(self):
        self.assertOutput("""
fn busca(d, k, si_no = nulo) {
    si contiene(d, k) { retorna d[k] }
    retorna si_no
}
x = busca({"a": 1}, "b")
imprimir(x, x == nulo, x != nulo, nulo == 0, nulo == "", texto(nulo))
imprimir(es_numero(nulo), no x, [1, nulo], {"k": nulo}, busca({"a": 1}, "a"))
si x { imprimir("verdad") } sino { imprimir("falso") }
imprimir([nulo] == [nulo], [nulo] == [0])
""", ["nulo", "1", "0", "0", "0", "nulo", "0", "1", "[1, nulo]",
      '{"k": nulo}', "1", "falso", "1", "0"])

    def test_errors(self):
        for body, message in {
            "x = nulo + 1": "se esperaba un numero y se recibio nulo",
            'x = "a" + nulo': "no se puede sumar nulo",
            "x = nulo < 1": "no se puede ordenar nulo",
            "x = {nulo: 1}": "nulo no puede ser una clave",
            "x = longitud(nulo)": "se esperaba un texto y se recibio nulo",
            "x = numero(nulo)": "nulo no es un numero",
            "recordar nulo": "se esperaba un texto y se recibio nulo",
        }.items():
            with self.subTest(body=body):
                self.assertFails(body, message)
        self.assertRejected("nulo = 3", "nulo")


class TestDotAccess(TestTextBase):
    """x.campo es x["campo"] (diccionarios)."""

    def test_read_write_and_nesting(self):
        self.assertOutput("""
p = {"nombre": "Ana", "pos": {"x": 1, "dt": 2}, "lista": [{"s": 5}]}
imprimir(p.nombre, p.pos.x, p.pos.dt, p.lista[0].s, p["pos"].x)
p.edad = 30
p.pos.x = p.pos.x + 10
imprimir(p.edad, p.pos.x)
fn mueve(q) {
    q.pos.dt = 9
    total = q.pos.x + q.pos.dt
    retorna total
}
imprimir(mueve(p), p.pos.dt)
""", ["Ana", "1", "2", "5", "1", "30", "11", "20", "9"])

    def test_errors(self):
        self.assertFails("p = {}\nx = p.nada", "clave no encontrada")
        self.assertRejected("p = {}\nx = p.", "nombre de campo tras '.'")
        self.assertRejected("p = {}\nx = p.3", "nombre de campo tras '.'")


class TestJson(TestTextBase):
    """a_json / de_json: listas y diccionarios como texto (y en la memoria)."""

    def test_round_trip_and_memory(self):
        self.assertOutput(r"""
x = {"nombre": "Ada", "pi": 3.141592653589793, "gustos": ["té", "a\nb"], "nada": nulo, 7: "siete", "sub": {"a": [1, [2, {}]]}}
j = a_json(x)
imprimir(j)
z = de_json(j)
imprimir(z["pi"] == x["pi"], z["7"], z["sub"]["a"][1][0], z["nada"] == nulo, z["gustos"] == x["gustos"])
imprimir(de_json(" [1, -2.5e3, true, false, null, \"\\u00e9\\ud83d\\ude00\"] "))
recordar "ficha " + a_json({"k": [1, 2]})
imprimir(de_json(trozo(recuperar_texto("ficha "), 6))["k"])
""", ['{"nombre": "Ada", "pi": 3.141592653589793, "gustos": ["té", "a\\nb"], '
      '"nada": null, "7": "siete", "sub": {"a": [1, [2, {}]]}}',
      "1", "siete", "2", "1", "1", '[1, -2500, 1, 0, nulo, "é😀"]', "[1, 2]"],
            db=True)
        # El JSON que escribe lo lee Python tal cual.
        r = self.run_body('imprimir(a_json({"a": [1.5, nulo, "x\ty"]}))')
        self.assertEqual(json.loads(r.stdout), {"a": [1.5, None, "x\ty"]})

    def test_errors(self):
        for body, message in {
            'x = de_json("[1, 2")': "se esperaba ',' o ']' en la posicion 5",
            'x = de_json("{1: 2}")': "se esperaba una clave",
            'x = de_json("[1] x")': "sobra texto",
            'x = de_json("[tru]")': "valor no valido",
            "x = de_json(3)": "se esperaba un texto",
            "l = [1]\nagregar(l, l)\nx = a_json(l)": "se contienen a si mismas",
        }.items():
            with self.subTest(body=body):
                self.assertFails(body, message)


class TestCollections(TestTextBase):
    """Listas y diccionarios (via VM)."""

    def test_dict_remove_keeps_index_and_order(self):
        """quitar no rehace el indice hash (vm_dict_unindex): miles de altas
        y bajas mezcladas, comparadas con un dict de Python."""
        import random
        r = random.Random(5)
        ref, lines = {}, ["d = {}"]
        for _ in range(3000):
            k = r.choice(["k" + str(r.randrange(400)), r.randrange(400)])
            if k in ref and r.random() < 0.5:
                del ref[k]
                lines.append(f"quitar(d, {k!r})".replace("'", '"'))
            else:
                ref[k] = r.randrange(1000)
                lines.append(f"d[{k!r}] = {ref[k]}".replace("'", '"'))
        lines.append("para k en d { imprimir(k, d[k]) }")
        lines.append('imprimir(contiene(d, "no esta"), longitud(d))')
        r = self.run_body("\n".join(lines))
        self.assertEqual(r.returncode, 0, r.stderr)
        want = []
        for k, v in ref.items():
            want += [str(k), str(v)]
        want += ["0", str(len(ref))]
        self.assertEqual(r.stdout.split("\n")[:-1], want)

    def test_literals_and_printing(self):
        self.assertOutput(r"""
imprimir([], {}, [1, 2.5, -3], ["a", "b\"\n\\"], [[1], {"k": [2]}])
imprimir({"a": 1, 2: "dos", "a": 3}, {1 + 1: 2 * 3})
l = [
    1,
    2,   # con comentario
]
imprimir(l, texto(l) + "!", [1234567, 0.1])""", [
            "[]", "{}", "[1, 2.5, -3]", r'["a", "b\"\n\\"]',
            '[[1], {"k": [2]}]', '{"a": 3, 2: "dos"}', "{2: 6}", "[1, 2]",
            "[1, 2]!", "[1234567, 0.1]"])

    def test_long_literals_do_not_fill_the_stack(self):
        numbers = list(range(700))
        pairs = ", ".join(f'"k{i}": {i}' for i in numbers)
        self.assertOutput(f"""
l = {numbers}
d = {{{pairs}}}
imprimir(longitud(l), l[699], longitud(d), d["k699"], d["k8"])
anidada = {"[" * 60}7{"]" * 60}
x = anidada
mientras longitud(texto(x)) > 1 {{ x = x[0] }}
imprimir(x)""", ["700", "699", "700", "699", "8", "7"])

    def test_huge_expressions_are_a_clear_error(self):
        n = 5000
        for body in ("[" * n + "]" * n, "(" * n + "1" + ")" * n,
                     "-" + " -" * n + " 1", "+".join(["1"] * n)):
            with self.subTest(body=body[:5]):
                r = self.run_body("a = 1\nx = " + body)
                self.assertEqual(r.returncode, 1)
                self.assertEqual(r.stdout, "")
                self.assertRegex(r.stderr, r"^Error: .*l4:c\d+: .*anidad")
        self.assertOutput("x = " + "+".join(["1"] * 200) + "\nimprimir(x)",
                          ["200"])

    def test_indexing(self):
        self.assertOutput("""
l = [10, 20, 30] d = {"a": 1, 5: [7, 8]} i = 1
imprimir(l[0], l[-1], l[i + 1], l[i -1], d["a"], d[5][1], "ñandú"[0],
         "ñandú"[-1], [4, 5][1], dividir("x y")[1])
l[0] = "x" l[-1] = l[1] + 1 l[longitud(l)] = 4
d["b"] = 2 d[5][0] = {} d[5][0]["z"] = 9
imprimir(l, d)""", ["10", "30", "30", "10", "1", "8", "ñ", "ú", "5", "y",
                     '["x", 20, 21, 4]', '{"a": 1, 5: [{"z": 9}, 8], "b": 2}'])

    def test_collections_are_shared_not_copied(self):
        self.assertOutput("""
a = [1] b = a c = copiar(a) agregar(b, 2)
imprimir(a, c, a == b, a == c)
fn anade(l, x) { agregar(l, x) }
fn cambia(l) { l = [0] retorna l }
anade(a, 3) imprimir(a, cambia(a), a)
registro = {}
fn anota(k) { registro[k] = obtener(registro, k, 0) + 1 }
anota("x") anota("x") imprimir(registro)
d = {"a": [1]} e = copiar(d) e["b"] = 2 agregar(e["a"], 2)
imprimir(d, e)""", ["[1, 2]", "[1]", "1", "0", "[1, 2, 3]", "[0]",
                    "[1, 2, 3]", '{"x": 2}', '{"a": [1, 2]}',
                    '{"a": [1, 2], "b": 2}'])

    def test_functions(self):
        self.assertOutput("""
l = [3, 1, 2]
imprimir(ordenar(l), l, ordenar(["b", "a", "B"]), ordenar([]))
imprimir(quitar(l, 0), quitar(l, -1), l, agregar(l, "z"))
d = {"a": 1, "b": 2, "c": 3}
imprimir(quitar(d, "a"), claves(d), obtener(d, "a", "no"), d["c"])
imprimir(contiene(l, "z"), contiene(l, 9), contiene(d, "b"),
         contiene(d, "a"), contiene([[1, 2]], [1, 2]))
imprimir(unir(["a", "b"], ", "), unir([], "x"), unir(["solo"], "x"))
imprimir(dividir("  a  b\tc "), dividir("a,,b,", ","), dividir("", ","),
         dividir(""), dividir("uno--dos", "--"))
imprimir(unir(dividir("gato y gato", "gato"), "perro"))
imprimir([1] + [2, 3], [] + [], longitud({"a": 1}), es_numero([1]))""", [
            "[1, 2, 3]", "[3, 1, 2]", '["B", "a", "b"]', "[]",
            "3", "2", "[1]", '[1, "z"]',
            "1", '["b", "c"]', "no", "3", "1", "0", "1", "0", "1",
            "a, b", "", "solo", '["a", "b", "c"]', '["a", "", "b", ""]',
            '[""]', "[]", '["uno", "dos"]', "perro y perro",
            "[1, 2, 3]", "[]", "1", "0"])

    def test_slices(self):
        self.assertOutput("""
l = [0, 1, 2, 3]
imprimir(trozo(l, 1), trozo(l, 1, 3), trozo(l, -2), trozo(l, 0, -1),
         trozo(l, 3, 1), trozo(l, -99, 99), trozo(l, 9))
imprimir(trozo("ñandú", 1), trozo("ñandú", 0, 1), trozo("ñandú", -2, -1),
         "[" + trozo("abc", 5) + "]")
c = trozo(l, 0) c[0] = 9 imprimir(l[0])""", [
            "[1, 2, 3]", "[1, 2]", "[2, 3]", "[0, 1, 2]", "[]",
            "[0, 1, 2, 3]", "[]", "andú", "ñ", "d", "[]", "0"])

    def test_equality_and_truth(self):
        cases = {
            "[1, [2]] == [1, [2]]": 1, "[1] == [2]": 0, "[1] != [1, 2]": 1,
            '{"a": 1, "b": 2} == {"b": 2, "a": 1}': 1, "[] == {}": 0,
            '{"a": 1} == {"b": 1}': 0, "[1] == 1": 0, '[""] == ""': 0,
            '["1"] == [1]': 0, "no []": 1, "no [0]": 0, "{} o 0": 0,
            "[1] y {1: 1}": 1, "[0 * -1] == [0]": 1,
        }
        self.assertOutput("\n".join(f"imprimir({e})" for e in cases),
                          [str(v) for v in cases.values()])

    def test_for_each(self):
        self.assertOutput("""
para x en [1, "a", [2]] { imprimir(x) }
para k en {"u": 1, 2: 3} { imprimir(k) }
para c en "añ" { imprimir(c) }
para x en [] { imprimir("nunca") }
l = [1, 2]
para x en l { si x < 4 { agregar(l, x + 2) } l2 = x x = 0 }
imprimir(l, l2)
d = {"a": 1, "b": 2}
para k en d { quitar(d, k) } imprimir(d)
fn suma(l) { t = 0 para x en l { para z en x { t = t + z } } retorna t }
imprimir(suma([[1, 2], [3]]))
para i en rango(2) { para x en [i] { imprimir(x) } }""", [
            "1", "a", "[2]", "u", "2", "a", "ñ", "[1, 2, 3, 4, 5]", "5",
            "{}", "6", "0", "1"])

    def test_dictionary_keys(self):
        self.assertOutput("""
d = {} d[1] = "n" d["1"] = "t" d[0] = "cero" d[-0] = "menos" d[1.5] = 1
imprimir(d, longitud(d))
g = {}
para i en rango(3000) { g["k" + texto(i)] = i g[i] = -i }
para i en rango(0, 3000, 2) { quitar(g, i) }
mal = 0
para i en rango(3000) {
    si g["k" + texto(i)] != i { mal = mal + 1 }
    si contiene(g, i) != i % 2 { mal = mal + 1 }
}
imprimir(mal, longitud(g), claves(g)[0], claves(g)[-1])""", [
            '{1: "n", "1": "t", 0: "menos", 1.5: 1}', "4", "0", "4500",
            "k0", "2999"])

    def test_cycles(self):
        self.assertOutput("""
l = [1] agregar(l, l) d = {} d["yo"] = d
imprimir(longitud(l), l[1][1][0], contiene(texto(l), "..."), l == l)
imprimir(longitud(d["yo"]["yo"]))
fn basura() { a = [] b = [a] agregar(a, b) agregar(a, "relleno") }
para i en rango(20000) { basura() }
imprimir(l[1][0])""", ["2", "1", "1", "1", "1", "1"])
        self.assertFails("a = [] agregar(a, a) b = [] agregar(b, b)\n"
                         "imprimir(a == b)", "demasiado anidadas")

    def test_exponential_structures_are_bounded(self):
        build = "l = [1, 1] para i en rango(60) { l = [l, l] }\n"
        self.assertOutput(build + "imprimir(longitud(l))", ["2"])
        self.assertFails(build + "imprimir(l)", "demasiado larga")
        self.assertFails(build + "a = l\n" + build + "imprimir(a == l)",
                         "demasiado grandes")

    def test_garbage_is_collected(self):
        # Sin recolector pasaria de 64 MiB; lo alcanzable se conserva.
        self.assertOutput("""
vivo = {"a": [1, ["hondo"]], "b": "texto" + "!"}
para i en rango(30000) {
    t = [] para j en rango(20) { agregar(t, [texto(j)]) }
}
d = {} para i en rango(100) { d[texto(i)] = [i] }
para i en rango(60000) { d[texto(i % 100)] = ["nuevo" + texto(i)] }
imprimir(vivo, longitud(d), d["99"])""", [
            '{"a": [1, ["hondo"]], "b": "texto!"}', "100", '["nuevo59999"]'])
        self.assertFails("l = [1] mientras 1 { l = l + l }", "64 MiB")
        self.assertFails("l = [] mientras 1 { agregar(l, [1]) }", "64 MiB")

    def test_runtime_errors(self):
        cases = {
            "[1][1]": "indice fuera de rango",
            "[1][-2]": "indice fuera de rango",
            "[][0]": "indice fuera de rango",
            "[1][0.5]": "numero entero", '[1]["a"]': "numero entero",
            '"abc"[3]': "indice fuera de rango",
            '{"a": 1}["b"]': "clave no encontrada",
            "{}[[1]]": "una clave debe ser", "{[1]: 2}": "una clave debe ser",
            "(1 + 1)[0]": "solo se puede indexar",
            "[1] + 1": "usa agregar", '[1] + "a"': "usa agregar",
            "{} + {}": "usa agregar", "[1] - [1]": "se esperaba un numero",
            "[1] < [2]": "no se puede ordenar", "-[1]": "se esperaba un numero",
            "numero([1])": "no es un numero", "spikes([0])": "un numero",
            "minusculas([1])": "se esperaba un texto",
            "longitud(5)": "se esperaba un texto",
            "agregar({}, 1)": "necesita una lista",
            "agregar(1, 1)": "necesita una lista",
            "quitar([], 0)": "indice fuera de rango",
            'quitar({}, "a")': "clave no encontrada",
            "quitar(1, 0)": "quitar necesita",
            "claves([1])": "necesita un diccionario",
            'ordenar([1, "a"])': "solo de numeros", "ordenar([[1]])": "solo de",
            'unir([1], ",")': "lista de textos", 'unir("a", ",")': "unir",
            'dividir("a", "")': "no puede estar vacio",
            "dividir([1])": "necesita un texto",
            "trozo({}, 1)": "una lista o un texto",
            'trozo([1], "a")': "numeros enteros",
            "copiar(1)": "copiar necesita",
            "obtener([1], 0, 0)": "necesita un diccionario",
            "contiene(1, [1])": "contiene necesita",
            "recuperar([1])": "se esperaba un texto",
        }
        for expr, message in cases.items():
            with self.subTest(expr=expr):
                self.assertFails(f"imprimir({expr})", message)
        for stmt, message in {
            "l = [1] l[2] = 0": "indice fuera de rango",
            't = "abc" t[0] = "x"': "no se puede modificar",
            "n = 5 n[0] = 1": "solo se puede asignar",
            "para x en 5 + 0 { }": "para necesita",
            "pensar [1]": "se esperaba un numero",
            "recordar [1]": "se esperaba un texto",
        }.items():
            with self.subTest(stmt=stmt):
                self.assertFails(stmt, message)

    def test_syntax_errors(self):
        for body, message in {
            "x = [1, 2": "falta ']'", "x = [1 2]": "se esperaba ']' o ','",
            "x = [,]": "expresion", "x = {1: 2": "falta '}'",
            "x = {1}": "':' tras la clave", "x = {1: }": "expresion",
            "x = [1][": "expresion", "x = [1] x[0": "falta ']'",
            "x = [1] x[0]": "se esperaba '='",
            "x = [1] x[0] + 1": "se esperaba '='",
            "x[0] = 1": "variable no definida",
            "x = [[1]\n[2]]": "se esperaba ']' o ','",
            "fn f(l = []) { }": "debe ser una constante",
            "fn f() { l[0] = 1 }": "variable no definida",
            "fn unir(a) { }": "nombre de funcion no valido",
            "x = trozo([1])": "espera de 2 a 3",
            "para x en { }": "se esperaba '{'",
        }.items():
            with self.subTest(body=body):
                self.assertRejected(body, message)

    def test_names_and_annotations(self):
        self.assertOutput("""
fn total(datos: lista, pesos: diccionario) {
    claves = 0 para x en datos { claves = claves + x * pesos[x] }
    retorna claves
}
trozo = [1, 2] imprimir(total(trozo, {1: 10, 2: 20}), trozo(trozo, 1))""",
                          ["50", "[2]"])

    def test_c_path_rejects_lists(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "l.soma"
            src.write_text("neuron LIF { }\nx = [1]\n")
            r, _ = run_soma_cli("run", str(src))
            self.assertEqual(r.returncode, 1)
            self.assertIn("vmrun", r.stdout + r.stderr)

    def test_demo(self):
        r, _ = run_soma_cli("vmrun", str(EXAMPLES / "vm_listas_demo.soma"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), [
            "100 pA: 0 spikes", "150 pA: 0 spikes", "200 pA: 15 spikes",
            "250 pA: 22 spikes", "300 pA: 29 spikes",
            "Responde a partir de 200 pA", "[200, 250, 300]"])


class TestReward(TestTextBase):
    """Conexiones desde el cuerpo y aprendizaje por recompensa (via VM)."""

    HEAD = "neuron LIF { i_ext: 0pA }\n" * 3 + "launch { dt 0.1 }\n"
    TRIAL = """
fn ensayo() { excitar 0 con 260 pensar 1000 excitar 0 con -260 }
"""

    def test_fast_path_matches_general_path(self):
        """En modo recompensa la VM calcula solo sinapsis vivas y decae las
        trazas al usarlas; SOMA_VM_SIN_ATAJO fuerza la via general. Mismos
        pesos y spikes."""
        body = """
semilla(7)
aprender_con_recompensa(200)
ins = [crear_neurona(0), crear_neurona(0), crear_neurona(0)]
outs = [crear_neurona(0), crear_neurona(0)]
para pre en ins { para post en outs { fijar_peso(conectar(pre, post, 20), 0.3 + azar() * 0.4) } }
para vuelta en rango(20) {
    pensar 300
    excitar ins[0] con 300 excitar ins[1] con 300
    pensar 200
    excitar ins[0] con -300 excitar ins[1] con -300
    si vuelta % 2 == 0 { recompensar(1) } sino { recompensar(-0.5) }
}
para c en conexiones() { imprimir(c[2]) }
imprimir(spikes(outs[0]), spikes(outs[1]))
"""
        rapida = self.run_body(body)
        os.environ["SOMA_VM_SIN_ATAJO"] = "1"
        try:
            general = self.run_body(body)
        finally:
            del os.environ["SOMA_VM_SIN_ATAJO"]
        self.assertEqual(rapida.returncode, 0, rapida.stderr)
        self.assertEqual(general.returncode, 0, general.stderr)
        lines = rapida.stdout.splitlines()
        self.assertEqual(len(lines), 8)
        self.assertNotEqual(lines[:6], ["0.5"] * 6)   # ha aprendido algo
        self.assertEqual(lines, general.stdout.splitlines())

    def test_connect_and_weights(self):
        self.assertOutput("""
a = conectar(0, 1, 60) b = conectar(1, 2, -30, 2.5)
imprimir(a, b, conexion(0, 1), conexion(1, 0), peso(a))
fijar_peso(a, 0.8) imprimir(peso(a)) fijar_peso(a, 0) imprimir(peso(a))""",
                          ["0", "1", "0", "-1", "0.5", "0.8", "0.001"])

    def test_connection_transmits_and_inhibits(self):
        self.assertOutput(self.TRIAL + """
conectar(0, 1, 60) ensayo() imprimir(spikes(0) > 0, spikes(1) > 0, spikes(2))
conectar(1, 2, -80) excitar 2 con 200 pensar 3000 libre = spikes(2)
excitar 1 con 400 pensar 3000
imprimir(spikes(2) - libre < libre)""", ["1", "1", "0", "1"])

    def test_weights_wait_for_the_reward(self):
        self.assertOutput(self.TRIAL + """
c = conectar(0, 1, 60) sin_usar = conectar(0, 2, 1)
aprender_con_recompensa(500)
ensayo() imprimir(peso(c))
cambio = recompensar(1)
imprimir(cambio > 0.01, peso(c) == 0.5 + cambio, recompensar(1))
ensayo() antes = peso(c) recompensar(-1) imprimir(peso(c) < antes)
ensayo() antes = peso(c) recompensar(0) recompensar(1)
imprimir(peso(c) == antes)
para i en rango(20) { ensayo() recompensar(5) } imprimir(peso(c))
para i en rango(20) { ensayo() recompensar(-5) }
# Baja hasta que la conexion ya no provoca spikes, y ahi se detiene.
imprimir(peso(c) < 0.1)
imprimir(peso(sin_usar))""", ["0.5", "1", "1", "0", "1", "1", "1", "1", "0.5"])

    def test_trace_fades_with_its_time_constant(self):
        def change(tau, wait):
            r = self.run_body(self.TRIAL + f"""
c = conectar(0, 1, 60) aprender_con_recompensa({tau})
ensayo() pensar {wait} imprimir(recompensar(1))""")
            self.assertEqual(r.returncode, 0, r.stderr)
            return float(r.stdout)
        # 200 ms mas de espera, sin actividad: factor exp(-200/tau).
        for tau in (100, 400):
            self.assertAlmostEqual(
                change(tau, 3000) / change(tau, 1000),
                math.exp(-200 / tau), delta=0.002)

    def test_inhibitory_connections_do_not_learn(self):
        self.assertOutput(self.TRIAL + """
c = conectar(0, 1, -20) aprender_con_recompensa(500)
excitar 1 con 300 ensayo() imprimir(recompensar(1), peso(c))""",
                          ["0", "0.5"])

    def test_random_is_reproducible(self):
        self.assertOutput("""
semilla(7) a = [azar(), azar(), azar()] semilla(7)
imprimir(a == [azar(), azar(), azar()], a[0] != a[1])
semilla(8) imprimir(azar() != a[0])
n = 0 total = 0 para i en rango(10000) {
    x = azar() total = total + x si x < 0 o x >= 1 { n = n + 1 } }
imprimir(n, abs(total / 10000 - 0.5) < 0.02)""", ["1", "1", "1", "0", "1"])

    def test_learned_weights_survive_a_snapshot(self):
        self.assertOutput(self.TRIAL + """
c = conectar(0, 1, 60) aprender_con_recompensa(500)
ensayo() recompensar(1) aprendido = peso(c)
guardar "c" fijar_peso(c, 0.1) cargar "c"
imprimir(peso(conexion(0, 1)) == aprendido, recompensar(1))""",
                          ["1", "0"], db=True)

    def test_errors(self):
        for body, message in {
            "conectar(0, 9, 10)": "fuera de rango",
            "conectar(0.5, 1, 10)": "fuera de rango",
            "conectar(-1, 1, 10)": "fuera de rango",
            "conectar(0, 1, 0)": "no puede ser 0",
            "conectar(0, 1, 5, -1)": "retardo",
            "conectar(0, 1, 5) conectar(0, 1, 5)": "ya estan conectadas",
            "imprimir(peso(0))": "no hay ninguna conexion",
            "imprimir(peso(conexion(0, 1)))": "no hay ninguna conexion",
            "conectar(0, 1, 5) fijar_peso(0, 2)": "entre 0 y 1",
            "recompensar(1)": "aprender_con_recompensa",
            "aprender_con_recompensa(0)": "mayor que 0",
            'conectar(0, 1, "a")': "se esperaba un numero",
        }.items():
            with self.subTest(body=body):
                self.assertFails(body, message)

    def test_demo_learns_and_relearns(self):
        src = (EXAMPLES / "vm_recompensa_demo.soma").read_text("utf-8")

        def hits(text, seed):
            text = text.replace("aprender_con", f"semilla({seed})\n"
                                "aprender_con", 1)
            r, _ = self._run(text)
            self.assertEqual(r.returncode, 0, r.stderr)
            return [int(line.split(":")[1].split()[0])
                    for line in r.stdout.splitlines() if "aciertos" in line]

        for seed in (1, 2, 3):
            with self.subTest(seed=seed):
                blocks = hits(src, seed)
                self.assertGreaterEqual(blocks[4], 19)
                self.assertGreaterEqual(blocks[9], 19)
        # Control: sin recompensa no mejora.
        control = hits(src.replace("recompensar(1)", "recompensar(0)")
                       .replace("recompensar(-1)", "recompensar(0)"), 1)
        self.assertLess(sum(control), 130)

    def _run(self, text):
        with tempfile.TemporaryDirectory(prefix="soma_rew_") as tmp:
            src = Path(tmp) / "r.soma"
            src.write_text(text, encoding="utf-8")
            return run_soma_cli("vmrun", str(src))


class TestGrowth(TestTextBase):
    """Crecimiento de la red desde el cuerpo (via VM)."""

    HEAD = "neuron LIF { i_ext: 0pA }\n" * 2 + "launch { dt 0.1 }\n"

    def test_new_neurons(self):
        self.assertOutput("""
excitar 0 con 300
imprimir(neuronas(), crear_neurona(), crear_neurona(0), neuronas())
pensar 1000 imprimir(spikes(0) > 0, spikes(2), spikes(3), voltaje(3))
excitar 3 con 300 antes = spikes(0) pensar 1000
imprimir(spikes(3) == spikes(0) - antes o spikes(3) > 0)""",
                          ["2", "2", "3", "4", "1", "0", "0", "-70", "1"])

    def test_clone_behaves_like_the_original(self):
        for decl, current in {
            "LIF { tau_m: 12ms, v_thresh: -52mV, r_m: 130MOhm, i_ext: 0pA }":
                300,
            "Izhikevich { a: 0.1, b: 0.2, c: -65, d: 2, i_ext: 0 }": 10,
            "AdEx { i_ext: 0pA }": 400, "HH { i_ext: 0 }": 10,
            "Multi { i_ext: 0pA }": 600,
        }.items():
            with self.subTest(decl=decl), unittest.mock.patch.object(
                    TestGrowth, "HEAD", f"neuron {decl}\nlaunch {{ dt 0.1 }}\n"):
                r = self.run_body(f"""
c = crear_neurona(0) excitar 0 con {current} excitar c con {current}
pensar 5000 imprimir(spikes(0), spikes(c), voltaje(0) == voltaje(c))""")
                self.assertEqual(r.returncode, 0, r.stderr)
                a, b, same = r.stdout.split()
                self.assertGreater(int(a), 0)
                self.assertEqual((a, same), (b, "1"))

    def test_disconnect_and_prune(self):
        self.assertOutput("""
a = conectar(0, 1, 60) b = conectar(1, 0, 60)
imprimir(conexiones())
desconectar(a) imprimir(conexion(0, 1), conexiones())
excitar 0 con 300 pensar 2000 imprimir(spikes(0) > 0, spikes(1))
fijar_peso(b, 0.04) imprimir(podar(0.04), podar(0.05), conexiones())
imprimir(conectar(0, 1, 10) < 2, longitud(conexiones()))""",
                          ["[[0, 1, 0.5], [1, 0, 0.5]]", "-1",
                           "[[1, 0, 0.5]]", "1", "0", "0", "1", "[]",
                           "1", "1"])

    def test_dead_slots_are_reused(self):
        self.assertOutput("""
mayor = 0
para i en rango(3000) {
    c = conectar(i % 2, 1 - i % 2, 10) mayor = max(mayor, c) desconectar(c)
}
imprimir(mayor)
a = conectar(0, 1, 10) desconectar(a) conectar(1, 0, 20) conectar(0, 1, 30)
guardar "x" cargar "x" imprimir(longitud(conexiones()))""", ["0", "2"],
                          db=True)

    def test_grows_past_the_old_fixed_sizes(self):
        # Antes: 1024 neuronas y 4096 sinapsis como maximo.
        self.assertOutput("""
para i en rango(1998) { crear_neurona(0) }
para i en rango(1999) {
    para d en [1, 2, 3] { si i + d < 2000 { conectar(i, i + d, 60) } }
}
excitar 0 con 300 pensar 3000
imprimir(neuronas(), longitud(conexiones()), spikes(0) > 0, spikes(5) > 0,
         spikes(1999))
guardar "g" crear_neurona() cargar "g"
imprimir(neuronas(), longitud(conexiones()))""",
                          ["2000", "5994", "1", "1", "0", "2000", "5994"],
                          db=True)

    def test_sprouting_links_what_fires_together(self):
        self.assertOutput("""
para i en rango(4) { crear_neurona(0) }
todas = [0, 1, 2, 3, 4, 5]
imprimir(brotar(todas, todas, 9, 20))
excitar 0 con 300 excitar 3 con 400 excitar 4 con 250 pensar 2000
nuevas = brotar([0, 0, 1], [3, 4, 5, 3, 0], 1, 20)
imprimir(conexiones())
brotar([0, 1], todas, 9, 20) imprimir(conexiones())
imprimir(brotar([0], todas, 9, 20), brotar([0], [3], 0, 5))
excitar 0 con -300 excitar 3 con -400 excitar 4 con -250 pensar 20000
imprimir(brotar([3], [4], 1, 20))""",
                          ["[]", "[[0, 3, 0.5]]",
                           "[[0, 3, 0.5], [0, 4, 0.5]]", "[]", "[]", "[]"])

    def test_grown_network_continues_in_another_run(self):
        with tempfile.TemporaryDirectory(prefix="soma_gro_") as tmp:
            db = str(Path(tmp) / "c.db")

            def run(body):
                src = Path(tmp) / "p.soma"
                src.write_text(self.HEAD + body, encoding="utf-8")
                r = subprocess.run(
                    [sys.executable, "-m", "src.soma", "vmrun", str(src), db],
                    capture_output=True, text=True, cwd=ROOT, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                return r.stdout.split("\n")[:-1]

            run('n = crear_neurona(0) fijar_peso(conectar(0, n, 60), 0.9)\n'
                'guardar "c"')
            self.assertEqual(
                run('cargar "c" imprimir(neuronas(), conexiones())\n'
                    'crear_neurona(2) excitar 0 con 300 pensar 2000\n'
                    'imprimir(spikes(2) > 0, neuronas())'),
                ["3", "[[0, 2, 0.9]]", "1", "4"])

    def test_errors(self):
        for body, message in {
            "crear_neurona(5)": "fuera de rango",
            "desconectar(0)": "no hay ninguna conexion",
            "c = conectar(0, 1, 5) desconectar(c) desconectar(c)":
                "no hay ninguna conexion",
            "c = conectar(0, 1, 5) desconectar(c) imprimir(peso(c))":
                "no hay ninguna conexion",
            "brotar(0, [1], 1, 5)": "dos listas",
            "brotar([0], [9], 1, 5)": "indice de neurona no valido",
            'brotar([0], ["a"], 1, 5)': "indice de neurona no valido",
            "brotar([0], [1], 0.5, 5)": "entero",
            "brotar([0], [1], 1, 0)": "no puede ser 0",
            "podar([1])": "se esperaba un numero",
            "mientras 1 { crear_neurona() }": "demasiadas neuronas",
        }.items():
            with self.subTest(body=body):
                self.assertFails(body, message)

    def test_demo_needs_to_grow(self):
        text = (EXAMPLES / "vm_crecimiento_demo.soma").read_text("utf-8")

        def final(source, seed):
            source = source.replace("aprender_con", f"semilla({seed})\n"
                                    "aprender_con", 1)
            with tempfile.TemporaryDirectory(prefix="soma_gro_") as tmp:
                src = Path(tmp) / "c.soma"
                src.write_text(source, encoding="utf-8")
                r, _ = run_soma_cli("vmrun", str(src))
            self.assertEqual(r.returncode, 0, r.stderr)
            last = [x for x in r.stdout.splitlines()
                    if x.startswith("aciertos")][-1]
            return int(last.split()[1]), int(last.split()[-1])

        fixed = text.replace("crece = verdadero", "crece = falso")
        self.assertNotEqual(fixed, text)
        for seed in (1, 2, 3):
            with self.subTest(seed=seed):
                hits, neurons = final(text, seed)
                self.assertGreaterEqual(hits, 25)
                self.assertEqual(neurons, 5)
                hits, neurons = final(fixed, seed)
                self.assertLessEqual(hits, 21)
                self.assertEqual(neurons, 4)


class TestStableLearning(TestTextBase):
    """Plasticidad por conexion, calibrar y aprender_caso (via VM)."""

    HEAD = "neuron LIF { i_ext: 0pA }\n" * 4 + "launch { dt 0.1 }\n"
    STIM = """
fn estimula(l, pasos) {
    para i en l { excitar i con 300 } pensar pasos
    para i en l { excitar i con -300 }
}
fn prueba(n, l) { antes = spikes(n) estimula(l, 5000) pensar 2000
    retorna spikes(n) - antes }
"""

    def test_plasticity_scales_the_change(self):
        def change(factor, mode):
            r = self.run_body(self.STIM + f"""
c = conectar(0, 1, 60) {mode}
fijar_plasticidad(c, {factor}) estimula([0], 1000)
{"recompensar(0.1)" if mode else ""}
imprimir(peso(c) - 0.5, plasticidad(c))""")
            self.assertEqual(r.returncode, 0, r.stderr)
            delta, read = map(float, r.stdout.split())
            self.assertEqual(read, factor)
            return delta
        for mode in ("aprender_con_recompensa(500)", ""):
            with self.subTest(mode=mode):
                full = change(1, mode)
                self.assertNotEqual(full, 0)
                self.assertEqual(change(0, mode), 0)
                if mode:
                    self.assertAlmostEqual(change(0.5, mode), full / 2,
                                           delta=abs(full) * 0.01)
                else:
                    self.assertLess(abs(change(0.5, mode)), abs(full))

    def test_calibrated_neuron_needs_all_its_inputs(self):
        for n in (2, 3):
            inputs = list(range(n))
            for start in (0.1, 500):
                with self.subTest(n=n, start=start):
                    parts = "".join(
                        f"imprimir(prueba(3, {inputs[:i] + inputs[i+1:]}))\n"
                        for i in inputs)
                    self.assertOutput(self.STIM + f"""
para i en {inputs} {{ conectar(i, 3, {start}) }}
estimula({inputs}, 1000) antes = [neuronas(), spikes(3), voltaje(3)]
imprimir(calibrar(3) > 0, antes == [neuronas(), spikes(3), voltaje(3)])
imprimir(peso(0), plasticidad(0)) pensar 5000
{parts}imprimir(prueba(3, {inputs}) > 0)""",
                        ["1", "1", "1", "0"] + ["0"] * n + ["1"])

    def test_calibrate_other_models(self):
        for decl, current in {"AdEx { i_ext: 0pA }": 300,
                              "Multi { i_ext: 0pA }": 300,
                              "Izhikevich { i_ext: 0 }": 300,
                              "HH { i_ext: 0 }": 300}.items():
            with self.subTest(decl=decl), unittest.mock.patch.object(
                    TestStableLearning, "HEAD",
                    "neuron LIF { i_ext: 0pA }\n" * 2 + f"neuron {decl}\n"
                    "launch { dt 0.1 }\n"):
                r = self.run_body(self.STIM + """
conectar(0, 2, 1) conectar(1, 2, 1) estimula([0, 1], 1000)
g = calibrar(2) pensar 5000
imprimir(g, prueba(2, [0]), prueba(2, [1]), prueba(2, [0, 1]))""")
                self.assertEqual(r.returncode, 0, r.stderr)
                g, one, two, both = map(float, r.stdout.split())
                self.assertGreater(g, 0)
                self.assertEqual((one, two), (0, 0))
                self.assertGreater(both, 0)

    def test_case_expectation_and_growth(self):
        self.assertOutput(self.STIM + """
conectar(0, 2, 20) conectar(1, 2, 20) conectar(0, 3, 20) conectar(1, 3, 20)
aprender_con_recompensa(200)
e = {}
para i en rango(30) { para s1 en [0, 1] {
    estimula([s1], 1000) imprimir_nada = aprender_caso(e, [s1], [2, 3], 1) } }
imprimir(e["[0]"] > 0.9, neuronas())
estimula([0, 1], 1000) imprimir(aprender_caso(e, [1, 0, 1], [2, 3], 1))
estimula([0, 1], 1000) nueva = aprender_caso(e, [1, 0], [2, 3], -1)
imprimir(nueva, neuronas(), conexion(nueva, 2) >= 0, conexion(nueva, 3) >= 0)
pensar 3000 imprimir(prueba(nueva, [0]), prueba(nueva, [1]),
                     prueba(nueva, [0, 1]) > 0)
# no crea otra, y practicar el conjunto no toca lo que ya sabia
antes = [peso(0), peso(1), peso(2), peso(3)] propio = peso(conexion(nueva, 2))
para i en rango(5) {
    estimula([0, 1], 1000) imprimir_nada = aprender_caso(e, [0, 1], [2, 3], -1)
}
imprimir(neuronas(), antes == [peso(0), peso(1), peso(2), peso(3)],
         peso(conexion(nueva, 2)) != propio)
# una señal suelta si puede seguir aprendiendo
estimula([0], 1000) aprender_caso(e, [0], [2, 3], -1)
imprimir(antes == [peso(0), peso(1), peso(2), peso(3)])""",
                          ["1", "4", "-1", "4", "5", "1", "1", "0", "0", "1",
                           "5", "1", "1", "0"])

    def test_grown_cases_survive_a_snapshot(self):
        self.assertOutput(self.STIM + """
conectar(0, 2, 20) conectar(1, 2, 20)
aprender_con_recompensa(200)
e = {"[0]": 0.9, "[1]": 0.9}
estimula([0, 1], 1000) n = aprender_caso(e, [0, 1], [2, 3], -1)
guardar "c" fijar_plasticidad(conexion(0, n), 1) cargar "c"
imprimir(n, plasticidad(conexion(0, n)), plasticidad(conexion(0, 2)))
estimula([0, 1], 1000)
imprimir(aprender_caso({"[0]": 0.9, "[1]": 0.9}, [0, 1], [2, 3], -1),
         neuronas())""", ["4", "0", "1", "-1", "5"], db=True)

    def test_snapshot_keeps_synapse_numbers(self):
        # Antes, al cargar, las sinapsis se reordenaban por (pre, post).
        self.assertOutput("""
a = conectar(1, 0, 10) b = conectar(0, 1, 10)
guardar "c" cargar "c"
imprimir(a, b, conexion(1, 0), conexion(0, 1))""",
                          ["0", "1", "0", "1"], db=True)

    def test_old_snapshot_table_is_migrated(self):
        # Una BD con la clave vieja (brain, pre, post) se migra al abrirla y
        # se carga con la numeracion de antes: ordenada por (pre, post).
        with tempfile.TemporaryDirectory(prefix="soma_idx_") as tmp:
            db = str(Path(tmp) / "v.db")
            src = Path(tmp) / "p.soma"

            def run(body):
                src.write_text(self.HEAD + body, encoding="utf-8")
                r = subprocess.run(
                    [sys.executable, "-m", "src.soma", "vmrun", str(src), db],
                    capture_output=True, text=True, cwd=ROOT, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                return r.stdout.split()
            run('conectar(1, 0, 10) conectar(0, 1, 10) guardar "c"')
            con = sqlite3.connect(db)
            cols = [r[1] for r in con.execute(
                "PRAGMA table_info(snapshot_synapses)") if r[1] != "syn_idx"]
            con.executescript(
                "CREATE TABLE viejo AS SELECT * FROM snapshot_synapses;"
                "DROP TABLE snapshot_synapses;")
            con.execute(
                "CREATE TABLE snapshot_synapses (brain TEXT NOT NULL, "
                "pre_idx INTEGER NOT NULL, post_idx INTEGER NOT NULL, "
                "delay REAL NOT NULL, conductance REAL NOT NULL, "
                "tau_rise REAL NOT NULL, tau_decay REAL NOT NULL, "
                "reversal REAL NOT NULL, w REAL NOT NULL, g REAL NOT NULL, "
                "g_rise REAL NOT NULL, is_basic INTEGER DEFAULT 0, "
                "active INTEGER DEFAULT 1, nmda INTEGER DEFAULT 0, "
                "rigidez REAL DEFAULT 0.0, "
                "PRIMARY KEY(brain, pre_idx, post_idx))")
            lista = ", ".join(cols)
            con.execute(f"INSERT INTO snapshot_synapses({lista}) "
                        f"SELECT {lista} FROM viejo")
            con.execute("DROP TABLE viejo")
            con.commit()
            con.close()
            self.assertEqual(
                run('cargar "c" imprimir(conexion(0, 1), conexion(1, 0))'),
                ["0", "1"])

    def test_old_snapshots_get_the_new_column(self):
        with tempfile.TemporaryDirectory(prefix="soma_rig_") as tmp:
            db = str(Path(tmp) / "v.db")
            src = Path(tmp) / "p.soma"

            def run(body):
                src.write_text(self.HEAD + body, encoding="utf-8")
                r = subprocess.run(
                    [sys.executable, "-m", "src.soma", "vmrun", str(src), db],
                    capture_output=True, text=True, cwd=ROOT, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                return r.stdout.split()
            run('conectar(0, 1, 60) guardar "c"')
            con = sqlite3.connect(db)
            con.execute("ALTER TABLE snapshot_synapses DROP COLUMN rigidez")
            con.commit()
            con.close()
            self.assertEqual(
                run('cargar "c" imprimir(plasticidad(0)) '
                    'fijar_plasticidad(0, 0.25) guardar "c" cargar "c" '
                    'imprimir(plasticidad(0))'), ["1", "0.25"])

    def test_errors(self):
        for body, message in {
            "plasticidad(0)": "no hay ninguna conexion",
            "conectar(0, 1, 5) fijar_plasticidad(0, 2)": "entre 0 y 1",
            "calibrar(0)": "no tiene entradas",
            "conectar(0, 1, 5) calibrar(1)": "estimula antes",
            "aprender_caso({}, [0], [1], 1)": "aprender_con_recompensa",
            "aprender_con_recompensa(9) aprender_caso([], [0], [1], 1)":
                "necesita un diccionario",
            "aprender_con_recompensa(9) aprender_caso({}, [], [1], 1)":
                "faltan entradas",
            "aprender_con_recompensa(9) aprender_caso({}, [0], [8], 1)":
                "indice de neurona",
            "aprender_con_recompensa(9) aprender_caso({}, [0], [1], 1, 0)":
                "mayor que 0",
            "aprender_con_recompensa(9) aprender_caso({}, [0], [1], 1, -1)":
                "mayor que 0",
            'e = {"[0]": 0.9, "[1]": 0.9} aprender_con_recompensa(9) '
            "aprender_caso(e, [0, 1], [2], -1)": "estimula antes",
        }.items():
            with self.subTest(body=body):
                self.assertFails(body, message)

    def test_demo_learns_without_forgetting(self):
        text = (EXAMPLES / "vm_aprendizaje_estable_demo.soma").read_text(
            "utf-8")
        full = "n_entradas = 8 n_salidas = 4 n_parejas = 10"
        self.assertIn(full, text)
        # Version reducida: la completa tarda 20 s (mucho mas con ASan).
        text = text.replace(full, "n_entradas = 4 n_salidas = 3 "
                            "n_parejas = 4")
        with tempfile.TemporaryDirectory(prefix="soma_est_") as tmp:
            src = Path(tmp) / "e.soma"
            src.write_text(text, encoding="utf-8")
            r, _ = run_soma_cli("vmrun", str(src))
        self.assertEqual(r.returncode, 0, r.stderr)
        before, after, pairs, grown = (
            float(x.split(":")[1].replace("%", ""))
            for x in r.stdout.splitlines())
        self.assertGreaterEqual(min(before, after, pairs), 85)
        self.assertLessEqual(grown, 4)


class TestLearningDialogue(unittest.TestCase):
    """Demo del dialogo que aprende de las respuestas del usuario."""

    def test_learns_corrects_and_remembers(self):
        demo = str(EXAMPLES / "vm_dialogo_aprende_demo.soma")
        with tempfile.TemporaryDirectory(prefix="soma_dla_") as tmp:
            def talk(*lines):
                r = subprocess.run(
                    [sys.executable, "-m", "src.soma", "vmrun", demo,
                     str(Path(tmp) / "d.db")], capture_output=True, text=True,
                    input="\n".join(lines) + "\n", cwd=ROOT, timeout=300)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                return r.stdout.splitlines()

            out = talk("hola", "no: buenos días", "¿qué tal?",
                       "no: muy bien", "¡Hola!", "bien", "qué tal", "adios")
            self.assertTrue(out[1].startswith("No se que decir"))
            self.assertEqual(out[5], "buenos días")
            self.assertEqual(out[7:], ["muy bien", "Hasta luego."])
            # Otro dia: recuerda, y acepta una correccion sin olvidar lo demas.
            out = talk("hola", "no: ¡ey!", "hola", "¿qué tal?", "adios")
            self.assertEqual(out[0], "Sigo donde lo dejamos: 3 palabras.")
            self.assertEqual([out[2], out[4], out[5]],
                             ["buenos días", "¡ey!", "muy bien"])

    def test_synonyms_word_order_and_memory(self):
        demo = str(EXAMPLES / "vm_dialogo_aprende_demo.soma")
        with tempfile.TemporaryDirectory(prefix="soma_ord_") as tmp:
            def talk(*lines):
                r = subprocess.run(
                    [sys.executable, "-m", "src.soma", "vmrun", demo,
                     str(Path(tmp) / "d.db")], capture_output=True, text=True,
                    input="\n".join(lines) + "\n", cwd=ROOT, timeout=300)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                return r.stdout.splitlines()

            out = talk("coche rojo", "no: red car", "perro muerde hombre",
                       "no: normal", "hombre muerde perro", "no: noticia",
                       "automóvil rojo", "perro muerde hombre",
                       "hombre muerde perro", "adios")
            # Sinonimo nunca enseñado y las mismas palabras en otro orden.
            self.assertEqual(out[-4:-1], ["red car", "normal", "noticia"])
            # Otro dia sigue distinguiendo el orden.
            out = talk("hombre muerde perro", "perro muerde hombre", "adios")
            self.assertEqual(out[0], "Sigo donde lo dejamos: 6 palabras.")
            self.assertEqual(out[2:4], ["noticia", "normal"])

    def test_deduces_unseen_combinations(self):
        # La transcripcion de la guia (LENGUAJE.md, «Un dialogo que aprende»).
        demo = str(EXAMPLES / "vm_dialogo_aprende_demo.soma")
        r = subprocess.run(
            [sys.executable, "-m", "src.soma", "vmrun", demo],
            capture_output=True, text=True, cwd=ROOT, timeout=300,
            input="\n".join([
                "perro rojo", "no: red dog", "gato azul", "no: blue cat",
                "perro azul", "no: blue dog", "gato rojo", "coche rojo",
                "no: red car", "coche azul", "automóvil rojo", "adios"]) + "\n")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = [x for x in r.stdout.splitlines() if not x.startswith("Gracias")]
        self.assertEqual(out[4:9], ["red cat", "red dog", "blue car",
                                    "red car", "Hasta luego."])

    def test_old_notes_still_load_and_new_ones_are_json(self):
        """lib/aprende: el apunte de antes (campos con tabuladores) se sigue
        leyendo; el nuevo es «nombres\\t» + JSON y conserva lo mismo."""
        prog = r"""neuron LIF { i_ext: 0pA }
launch { dt 0.1 }
import aprende
viejo = "nombres	p=1=hola	r0=2=buenos	r1=3=dias	r2=4=.	l=1=buenos dias ."
leer_apunte(viejo)
imprimir(palabras["hola"], ranuras["1"]["dias"], lecciones["[1]"][1])
nuevo = apuntar()
imprimir(trozo(nuevo, 0, 8) == "nombres	", de_json(trozo(nuevo, 8)).version)
imprimir(de_json(trozo(nuevo, 8)).lecciones)
"""
        with tempfile.TemporaryDirectory(prefix="soma_apu_") as tmp:
            src = Path(tmp) / "a.soma"
            src.write_text(prog, encoding="utf-8")
            r, _ = run_soma_cli("vmrun", str(src))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), [
            "1", "3", '["buenos", "dias", "."]', "1", "2",
            '[[[1], ["buenos", "dias", "."]]]'])

    def test_sleep_consolidates(self):
        """«duerme» repasa lo aprendido (dormir, lib/aprende) y deduce."""
        demo = str(EXAMPLES / "vm_dialogo_aprende_demo.soma")
        r = subprocess.run(
            [sys.executable, "-m", "src.soma", "vmrun", demo],
            capture_output=True, text=True, cwd=ROOT, timeout=300,
            input="perro rojo\nno: red dog\ngato azul\nno: blue cat\n"
                  "perro azul\nno: blue dog\nduerme\ngato rojo\nadios\n")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout.splitlines()
        self.assertRegex(out[-3], r"^Zzz: \d+ repasos, \d+ conexiones podadas\.$")
        self.assertEqual(out[-2:], ["red cat", "Hasta luego."])

    def test_searches_and_checks_plan_for_new_goal(self):
        """responder (lib/aprende): un paso que no encaja en lo enseñado
        no se dice; se busca el plan con los moldes y los votos de la red."""
        with tempfile.TemporaryDirectory(prefix="soma_bus_") as tmp:
            src = Path(tmp) / "b.soma"
            src.write_text(
                "neuron LIF { i_ext: 0pA }\nlaunch { dt 0.1 }\n"
                "import aprende\naprender_con_recompensa(200)\n"
                'fn lec(f, r) { ensenar(secuencia_de(f), dividir(r) + [FIN]) }\n'
                'lec("lava leche", "abre el grifo ; lava leche ; seca leche")\n'
                'lec("lava te", "abre el grifo ; lava te ; seca te")\n'
                'lec("haz arroz", "hierve agua ; echa arroz ; sirve la taza")\n'
                'sec = secuencia_de("lava arroz")\n'
                'imprimir(comprobada(dividir("abre el grifo ; lava arroz ; '
                'seca leche"), sec))\n'
                'imprimir(comprobada(dividir("abre el grifo ; lava arroz ; '
                'seca arroz"), sec))\n'
                "r = responder(sec)\n"
                'imprimir(unir(r[0], " ")) imprimir(r[1])\n'
                'r = responder(secuencia_de("vuela"))\n'
                "imprimir(longitud(r[0]), r[1])\n")
            r, _ = run_soma_cli("vmrun", str(src))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(r.stdout.splitlines(), [
                "0", "1", "abre el grifo ; lava arroz ; seca arroz", "1",
                "0", "0"])

    def test_impossible_voltage_is_not_saved(self):
        with tempfile.TemporaryDirectory(prefix="soma_nan_") as tmp:
            src = Path(tmp) / "n.soma"
            src.write_text("neuron HH { i_ext: 0 }\nlaunch { dt 0.1 }\n"
                           'excitar 0 con -600 pensar 1000 guardar "x"\n')
            r, _ = run_soma_cli("vmrun", str(src))
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn("voltaje imposible", r.stderr)


def _whisper_model():
    env = os.environ.get("SOMA_WHISPER_MODEL")
    path = Path(env) if env else ROOT / "modelos" / "ggml-small-q5_1.bin"
    return path if path.is_file() and path.stat().st_size > 0 else None


class TestPersona(TestTextBase):
    """lib/persona.soma (escrita en Soma) y la primitiva configurar_voz."""

    def test_fields(self):
        self.assertOutput("""
import persona
imprimir(persona("nombre") == "")
ser({"nombre": "Ada", "estilo": "cercano", "edad": 3})
imprimir(persona("nombre"), persona("estilo"), persona("edad") + 1)
ser({"nombre": "Eva"})
imprimir(persona("nombre"), persona("estilo") == "")
""", ["1", "Ada", "cercano", "4", "Eva", "1"])

    def test_voice_follows_the_persona(self):
        def size(body):
            with tempfile.TemporaryDirectory(prefix="soma_per_") as tmp:
                wav = Path(tmp) / "x.wav"
                r = self.run_body(
                    body + f'\ndecir("Una frase para medir la voz", '
                    f'"{wav}")')
                self.assertEqual(r.returncode, 0, r.stderr)
                return wav.stat().st_size, wav.read_bytes()
        normal = size("")
        rapida = size('configurar_voz("", 300)')
        aguda = size('configurar_voz("", 0, 90)')
        self.assertLess(rapida[0], normal[0] * 0.8)
        self.assertNotEqual(aguda[1], normal[1])
        # La biblioteca usa la misma primitiva.
        self.assertEqual(size('import persona\nser({"velocidad": 300})'),
                         rapida)

    def test_errors(self):
        self.assertFails('configurar_voz("xx-no-existe")',
                         "configurar_voz: espeak-ng no tiene la voz "
                         "xx-no-existe")
        self.assertFails("configurar_voz(3)", "texto")
        for body, message in {
            "x = configurar_voz()": "configurar_voz",
            # Los bloques de antes dicen que biblioteca usar.
            'persona { nombre: "a" }': "import persona",
            'herramienta x { cmd: "ls" }': "import herramientas",
        }.items():
            with self.subTest(body=body):
                self.assertRejected(body, message)


class TestEpisodic(TestTextBase):
    """Fuente y fecha de los recuerdos (primitivas) y lib/episodica.soma:
    con_quien, interlocutor, recuerdos, quien_dijo y cuando."""

    def _run_db(self, db, body):
        with tempfile.TemporaryDirectory(prefix="soma_epi_") as tmp:
            src = Path(tmp) / "p.soma"
            src.write_text(self.HEAD + "import episodica\n" + body,
                           encoding="utf-8")
            r = subprocess.run(
                [sys.executable, "-m", "src.soma", "vmrun", str(src), db],
                capture_output=True, text=True, cwd=ROOT, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.splitlines()

    def test_primitives(self):
        hoy = datetime.date.today()
        self.assertOutput("""
imprimir(fuente() == "")
recordar "sin fuente"
fuente("sensor 1") recordar "dato del sensor"
imprimir(fuente(), fuente_de("dato del sensor"), fuente_de("sin fuente") == "")
imprimir(recuerdos_de("sensor 1", fecha_local(), fecha_local()))
imprimir(recuerdos_de("sensor 1", fecha_local(1), ""), longitud(recuerdos_de("", "", "")))
imprimir(fecha_local(), fecha_local(-1), longitud(fecha_de("sin fuente")))
""", ["1", "sensor 1", "sensor 1", "1", '["dato del sensor"]', "[]", "2",
      hoy.isoformat(), (hoy - datetime.timedelta(days=1)).isoformat(), "16"],
            db=True)

    def test_who_said_what(self):
        self.assertOutput("""
import episodica
imprimir(interlocutor() == "")
recordar "el cielo es azul"
con_quien("Fabian") imprimir(interlocutor())
recordar "mi perro se llama Toby"
recordar "manana voy al taller"
con_quien("Ana") recordar "me gusta el te"
con_quien("")
imprimir(recuerdos("Fabian"), recuerdos("Ana", "hoy"), longitud(recuerdos("")))
imprimir(quien_dijo("me gusta el te"), quien_dijo("el cielo es azul") == "",
         quien_dijo("nada") == "")
imprimir(longitud(cuando("mi perro se llama Toby")), cuando("nada") == "")
""", ["1", "Fabian",
      '["manana voy al taller", "mi perro se llama Toby"]',
      '["me gusta el te"]', "4", "Ana", "1", "1", "16", "1"], db=True)

    def test_time_windows(self):
        with tempfile.TemporaryDirectory(prefix="soma_epi_") as tmp:
            db = str(Path(tmp) / "m.db")
            self._run_db(db, 'recordar "hoy" recordar "ayer" '
                             'recordar "hace diez dias" recordar "simulado"')
            ahora = datetime.datetime.now(datetime.timezone.utc)

            def iso(dias):
                t = ahora - datetime.timedelta(days=dias)
                return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")
            con = sqlite3.connect(db)
            for contenido, fecha in (("ayer", iso(1)),
                                     ("hace diez dias", iso(10)),
                                     ("simulado", "12345.0")):
                con.execute("UPDATE engrams SET creado_en=? WHERE contenido=?",
                            (fecha, contenido))
            con.commit()
            con.close()
            local = (ahora - datetime.timedelta(days=10)).astimezone()
            self.assertEqual(self._run_db(db, """
imprimir(recuerdos("", "hoy"), recuerdos("", "ayer"))
imprimir(recuerdos("", "semana"), recuerdos("", "mes"))
imprimir(longitud(recuerdos("")), cuando("simulado") == "")
imprimir(cuando("hace diez dias"))"""), [
                '["hoy"]', '["ayer"]', '["ayer", "hoy"]',
                '["hace diez dias", "ayer", "hoy"]', "4", "1",
                local.strftime("%Y-%m-%d %H:%M")])

    def test_each_body_has_its_own_episodes(self):
        with tempfile.TemporaryDirectory(prefix="soma_epi_") as tmp:
            db = str(Path(tmp) / "m.db")
            self.assertEqual(self._run_db(db, """
con_quien("Fabian") recordar "dato de default"
abrir_sesion "otro" recordar "dato de otro"
imprimir(recuerdos("Fabian"), quien_dijo("dato de default") == "")
cerrar_sesion
imprimir(recuerdos("Fabian"))"""), ['["dato de otro"]', "1",
                                     '["dato de default"]'])

    def test_old_db_gets_the_column(self):
        with tempfile.TemporaryDirectory(prefix="soma_epi_") as tmp:
            db = str(Path(tmp) / "m.db")
            self._run_db(db, 'recordar "viejo"')
            con = sqlite3.connect(db)
            con.execute("ALTER TABLE engrams DROP COLUMN quien")
            con.commit()
            con.close()
            self.assertEqual(self._run_db(db, """
con_quien("Ana") recordar "nuevo"
imprimir(recuerdos("Ana"), quien_dijo("viejo") == "")"""),
                             ['["nuevo"]', "1"])

    def test_demo(self):
        src = (EXAMPLES / "vm_episodica_demo.soma").read_text("utf-8")
        with tempfile.TemporaryDirectory(prefix="soma_epi_") as tmp:
            path = Path(tmp) / "demo.soma"
            path.write_text(src, encoding="utf-8")
            r = subprocess.run(
                [sys.executable, "-m", "src.soma", "vmrun", str(path),
                 str(Path(tmp) / "m.db")],
                input="hola\nsoy Fabian\nmi perro se llama Toby\n"
                      "manana llevo el coche al taller\nsoy Ana\n"
                      "me encanta el te verde\nque te dije hoy\n"
                      "quien te dijo algo del coche?\n"
                      "quien te dijo algo de la luna?\nadios\n",
                capture_output=True, text=True, cwd=ROOT, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines()[1:], [
            "Antes dime quien eres: soy NOMBRE", "Encantada, Fabian.",
            "Lo recordare, Fabian.", "Lo recordare, Fabian.",
            "Encantada, Ana.", "Lo recordare, Ana.",
            "Me dijiste: me encanta el te verde",
            "Fabian me dijo: manana llevo el coche al taller",
            "No lo se.", "Hasta luego."])

    def test_errors(self):
        self.assertOutput('import episodica\nimprimir(recuerdos("", "luego"))',
                          ['recuerdos: cuando es "", "hoy", "ayer", '
                           '"semana" o "mes"', "[]"], db=True)
        self.assertFails("x = recuerdos_de(1, \"\", \"\")", "texto")
        self.assertFails("fuente(3)", "texto")
        for body, message in {
            "x = recuerdos_de()": "recuerdos_de",
            'x = fuente("a", "b")': "fuente",
            "x = fecha_de()": "fecha_de",
            "x = fecha_local(1, 2)": "fecha_local",
        }.items():
            with self.subTest(body=body):
                self.assertRejected(body, message)


class TestTools(TestTextBase):
    """La primitiva proceso() y lib/herramientas.soma (herramienta, usar)."""

    def _run(self, body, db=None):
        # Sin terminal de control (nueva sesion): «confirmar» no puede
        # preguntar y se deniega, en vez de esperar una respuesta.
        with tempfile.TemporaryDirectory(prefix="soma_her_") as tmp:
            path = Path(tmp) / "p.soma"
            path.write_text(self.HEAD + body, encoding="utf-8")
            args = [sys.executable, "-m", "src.soma", "vmrun", str(path)]
            if db is not None:
                args.append(db)
            return subprocess.run(args, capture_output=True, text=True,
                                  cwd=ROOT, timeout=60, stdin=subprocess.DEVNULL,
                                  start_new_session=True)

    def test_process_without_shell(self):
        r = self._run("""
r = proceso("echo hola", ["mundo", 3, "$(whoami); ls"], "libre", 10)
imprimir(r["ok"], r["salida"], r["codigo"])
imprimir(proceso("false", [], "libre", 10)["codigo"],
         proceso("programa-que-no-existe-xyz", [], "libre", 10)["codigo"])
imprimir(proceso("sleep 5", [], "libre", 0.5)["codigo"],
         proceso("rm --", ["/tmp/x"], "confirmar", 10, "borra")["codigo"])
""")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), [
            "1", "hola mundo 3 $(whoami); ls", "0", "1", "127", "-2", "-1"])

    def test_whitelist_in_soma(self):
        r = self._run("""
import herramientas
imprimir(usar("eco")["codigo"], usar("eco")["salida"])
herramienta("eco", "echo hola", permiso = "libre")
herramienta("borrar", "rm --")
imprimir(usar("eco", ["mundo"])["salida"], usar("borrar", ["/tmp/x"])["codigo"])
imprimir(herramienta("x", "ls", permiso = "siempre"))
""")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), [
            "-3", "herramienta no declarada: eco", "hola mundo", "-1",
            'herramienta x: permiso es "libre" o "confirmar"', "0"])

    def test_each_use_is_audited(self):
        with tempfile.TemporaryDirectory(prefix="soma_her_") as tmp:
            db = str(Path(tmp) / "m.db")
            r = self._run('import herramientas\n'
                          'herramienta("eco", "echo", permiso = "libre")\n'
                          'herramienta("rm", "rm")\n'
                          'usar("eco") usar("rm", ["x"])', db)
            self.assertEqual(r.returncode, 0, r.stderr)
            con = sqlite3.connect(db)
            rows = con.execute("SELECT objeto, detalle_json FROM audit_log"
                               " WHERE accion='proceso' ORDER BY id"
                               ).fetchall()
            con.close()
        self.assertEqual(rows, [
            ("echo", '{"permitido":1,"codigo":0}'),
            ("rm", '{"permitido":0,"codigo":-1}')])

    def test_demo(self):
        r = subprocess.run(
            [sys.executable, "-m", "src.soma", "vmrun",
             str(EXAMPLES / "vm_herramientas_demo.soma")],
            input="que hora es\nque dia es\ncuanto espacio queda\n"
                  "limpia la papelera\nvuela\nadios\n",
            capture_output=True, text=True, cwd=ROOT, timeout=60,
            start_new_session=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.splitlines()
        self.assertRegex(lines[1], r"^Son las \d\d:\d\d\.$")
        self.assertRegex(lines[2], r"^Hoy es \d\d/\d\d/\d{4}\.$")
        self.assertRegex(lines[3], r"^Quedan \S+ libres\.$")
        self.assertEqual(lines[4:], ["Vale, no la toco.",
                                     "Eso no se hacerlo.", "Hasta luego."])

    @unittest.skipUnless(shutil.which("script"), "falta script (util-linux)")
    def test_confirm_asks_on_the_terminal(self):
        # script(1) da al programa una terminal; se responde «s» y luego «n».
        with tempfile.TemporaryDirectory(prefix="soma_her_") as tmp:
            path = Path(tmp) / "p.soma"
            path.write_text(self.HEAD + """
import herramientas
herramienta("eco", "echo", descripcion = "repite")
imprimir(usar("eco", ["uno"])["salida"], usar("eco", ["dos"])["codigo"])
""", encoding="utf-8")
            cmd = f"{sys.executable} -m src.soma vmrun {path}"
            feeder = subprocess.Popen(
                ["script", "-qec", cmd, "/dev/null"], cwd=ROOT,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                start_new_session=True)
            out = ""
            for answer in ("s", "n"):
                while "(s/n)" not in out[out.rfind("Soma quiere"):]:
                    line = feeder.stdout.read(1)
                    self.assertTrue(line, out)
                    out += line
                feeder.stdin.write(answer + "\n")
                feeder.stdin.flush()
                out = out.replace("(s/n)", "(respondido)")
            rest, _ = feeder.communicate(timeout=60)
        out += rest
        self.assertIn('ejecutar "echo" (repite): echo uno', out)
        self.assertIn("\nuno", out.replace("\r", ""))
        self.assertTrue(out.replace("\r", "").rstrip().endswith("-1"), out)

    def test_errors(self):
        for body, message in {
            "x = proceso()": "proceso",
            'x = proceso("ls", [], "libre")': "proceso",
        }.items():
            with self.subTest(body=body):
                self.assertRejected(body, message)
        for body, message in {
            'proceso("", [], "libre", 1)': "cmd debe ser un texto no vacio",
            'proceso("ls", [], "siempre", 1)': "permiso es",
            'proceso("ls", [], "libre", 0)': "tiempo debe ser > 0",
            'proceso("echo", 3, "libre", 1)': "lista",
            'proceso("echo", [[1]], "libre", 1)': "texto o un numero",
        }.items():
            with self.subTest(body=body):
                r = self._run(body)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn(message, r.stderr)


class TestImport(TestTextBase):
    """import nombre: modulos .soma junto al programa o en lib/."""

    def _program(self, tmp, files, main):
        for name, text in files.items():
            (Path(tmp) / f"{name}.soma").write_text(text, encoding="utf-8")
        path = Path(tmp) / "main.soma"
        path.write_text(self.HEAD + main, encoding="utf-8")
        # Desde otra carpeta: los modulos se buscan junto al programa.
        return run_soma_cli("vmrun", str(path))[0]

    def test_shared_names_and_loaded_once(self):
        with tempfile.TemporaryDirectory(prefix="soma_imp_") as tmp:
            r = self._program(tmp, {"saludos": """
contador = 1
fn saluda(quien) { retorna "hola " + quien }
imprimir("cargando")
"""}, "import saludos\nimport saludos\ncontador = contador + 1\n"
      'imprimir(saluda("Ana"), contador)\n')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), ["cargando", "hola Ana", "2"])

    def test_errors_say_which_file(self):
        with tempfile.TemporaryDirectory(prefix="soma_imp_") as tmp:
            files = {"calc": "\nfn divide(a, b) { retorna a / b }\n",
                     "roto": "x = (1 +\n", "a": "import b\n",
                     "b": "import a\n",
                     "conneu": "neuron LIF { i_ext: 0pA }\n",
                     "conper": 'persona { nombre: "x" }\n'}
            for main, message in {
                "import calc\nimprimir(divide(1, 0))":
                    "error VM calc.soma l2:c29: division por cero",
                "import roto": "Error: Sintaxis error roto.soma l",
                "import nada": "no se encuentra el modulo nada",
                "import a": "b.soma l1:c8: import circular: a -> b -> a",
                "import conneu": "neuron: solo en el programa principal",
                "import conper": "conper.soma l1:c1: persona { } ya no es "
                                 "parte del lenguaje",
                "import calc como c\nx = c": "c es un modulo: usa c.nombre",
                "import calc como c\nc = 1": "c es un modulo",
                "import calc como c\nx = c.nada": "no tiene la variable nada",
                "import calc como c\nx = c.otra(1)": "funcion desconocida: c.otra",
                "import calc como c\nx = divide(1, 2)":
                    "funcion desconocida: divide",
                "x = 1\nimport calc como x": "x ya es un nombre del programa",
            }.items():
                with self.subTest(main=main):
                    r = self._program(tmp, files, main + "\n")
                    self.assertEqual(r.returncode, 1, r.stdout)
                    self.assertIn(message, r.stderr)

    def test_import_como_has_its_own_namespace(self):
        """import m como a: los nombres de m son a.nombre; dos alias son dos
        copias con su propio estado; el programa puede repetir sus nombres."""
        with tempfile.TemporaryDirectory(prefix="soma_imp_") as tmp:
            r = self._program(tmp, {"contador": """
cuenta = {"n": 0}
PASO = 1
fn sube(k = 1) {
    cuenta.n = cuenta.n + k
    retorna doble(cuenta.n)
}
fn doble(x) { retorna 2 * x }
para i en rango(2) { sube() }
"""}, """import contador como a
import contador como b
fn doble(x) { retorna 100 * x }
a.sube(5)
imprimir(a.cuenta.n, b.cuenta.n, a.PASO, doble(1), a.doble(3))
imprimir(b.sube())
""")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(),
                         ["7", "2", "1", "100", "6", "6"])

    def test_library_with_alias(self):
        with tempfile.TemporaryDirectory(prefix="soma_imp_") as tmp:
            r = self._program(tmp, {}, """
import aprende como ap
import persona como yo
yo.ser({"nombre": "Ada"})
aprender_con_recompensa(200)
sec = ap.secuencia_de("hola")
ap.ensenar(sec, ["buenos", "dias", ap.FIN])
imprimir(unir(ap.responder(sec)[0], " "), yo.persona("nombre"))
""")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout, "buenos dias\nAda\n")

    def test_library_from_lib(self):
        # lib/aprende.soma se encuentra aunque el programa este en otro sitio.
        with tempfile.TemporaryDirectory(prefix="soma_imp_") as tmp:
            r = self._program(tmp, {}, """
import aprende
aprender_con_recompensa(200)
sec = secuencia_de("hola")
ensenar(sec, ["buenos", "dias", FIN])
imprimir(unir(leer_respuesta(activar(entradas_de(sec), [])), " "))
""")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout, "buenos dias\n")


class TestChatBasico(unittest.TestCase):
    """Aprendizaje basico para que una red hable por chat: se le enseñan
    unas frases de charla corrigiendola, duerme, conversa (tambien con una
    frase que no se le enseño asi) y al dia siguiente lo recuerda.
    Programa: examples/vm_dialogo_aprende_demo.soma (red en lib/aprende)."""

    CHARLA = [("hola", "hola, ¿qué tal?"), ("como estas", "muy bien, gracias"),
              ("como te llamas", "me llamo soma"), ("que haces", "aprendo de ti"),
              ("que te gusta", "me gustan los spikes")]

    def _chat(self, db, lines):
        r = subprocess.run(
            [sys.executable, "-m", "src.soma", "vmrun",
             str(EXAMPLES / "vm_dialogo_aprende_demo.soma"), db],
            input="\n".join(lines) + "\n", capture_output=True, text=True,
            cwd=ROOT, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout.splitlines()

    def test_learns_to_chat_sleeps_and_remembers(self):
        preguntas = [q for q, _ in self.CHARLA]
        respuestas = [a for _, a in self.CHARLA]
        with tempfile.TemporaryDirectory(prefix="soma_chat_") as tmp:
            db = str(Path(tmp) / "chat.db")
            ensenar = []
            for q, a in self.CHARLA:
                ensenar += [q, "no: " + a]
            out = self._chat(db, ensenar + preguntas + ["duerme"] + preguntas
                             + ["hola soma", "adios"])
            # Antes de enseñarle no sabe que decir.
            self.assertTrue(out[1].startswith("No se que decir"))
            # Despierta ya contesta bien lo que le enseñaron.
            despierta = out[11:16]
            self.assertEqual(despierta, respuestas)
            self.assertRegex(out[16], r"^Zzz: \d+ repasos")
            # Tras dormir, todo; y deduce una frase que no le enseñaron asi.
            self.assertEqual(out[17:22], respuestas)
            self.assertEqual(out[22], "hola, ¿qué tal?")
            self.assertEqual(out[-1], "Hasta luego.")
            # Otro dia, con la misma base de datos: lo recuerda.
            out = self._chat(db, preguntas + ["adios"])
            self.assertEqual(out[0], "Sigo donde lo dejamos: 9 palabras.")
            self.assertEqual(out[2:7], respuestas)


class TestAssistant(unittest.TestCase):
    """examples/asistente.soma: aprende respuestas con acciones (!hora...)."""

    def test_learns_actions_and_remembers(self):
        demo = str(EXAMPLES / "asistente.soma")
        with tempfile.TemporaryDirectory(prefix="soma_asi_") as tmp:
            def talk(*lines):
                r = subprocess.run(
                    [sys.executable, "-m", "src.soma", "vmrun", demo,
                     str(Path(tmp) / "a.db")], capture_output=True, text=True,
                    input="\n".join(lines) + "\n", cwd=ROOT, timeout=300,
                    start_new_session=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                return r.stdout.splitlines()[1:]
            out = talk("soy Fabian", "que hora es", "no: son las !hora",
                       "como te llamas", "no: me llamo !nombre",
                       "como te llamas", "dime la hora", "adios")
            self.assertEqual(out[:4], ["Hola, Fabian.",
                                       "No se que decir. Enseñame con no: "
                                       "y la respuesta.", "Entendido.",
                                       out[3]])
            self.assertEqual(out[4:6], ["Entendido.", "me llamo Ada"])
            self.assertRegex(out[6], r"^son las \d\d:\d\d$")
            # Otra sesion: recuerda lo aprendido y quien dijo que.
            out = talk("soy Ana", "como te llamas", "que te conte hoy",
                       "no: me dijiste !hoy", "soy Fabian", "que te conte hoy",
                       "adios")
            self.assertEqual(out[:2], ["Hola, Ana.", "me llamo Ada"])
            self.assertEqual(out[-2:], [
                "me dijiste dime la hora; como te llamas; como te llamas; "
                "que hora es", "Hasta luego."])

    def test_plans(self):
        """«no: A ; B» enseña un plan: hace cada paso que entiende (que a su
        vez puede ser un plan) y dice el resto; deduce planes no vistos."""
        demo = str(EXAMPLES / "asistente.soma")
        with tempfile.TemporaryDirectory(prefix="soma_asi_") as tmp:
            def talk(*lines):
                r = subprocess.run(
                    [sys.executable, "-m", "src.soma", "vmrun", demo,
                     str(Path(tmp) / "a.db")], capture_output=True, text=True,
                    input="\n".join(lines) + "\n", cwd=ROOT, timeout=300,
                    start_new_session=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                return r.stdout.splitlines()[1:]
            out = talk("soy Fabian", "que hora es", "no: son las !hora",
                       "empieza el dia", "no: hola !tu; que hora es",
                       "buenos dias", "no: empieza el dia ; y sonrie",
                       "buenos dias", "bucle", "no: bucle ; que hora es",
                       "bucle", "adios")
            hora = r"^son las \d\d:\d\d$"
            # Un plan dentro de otro; «y sonrie» no lo entiende: lo dice.
            self.assertEqual(out[8:10], ["hola Fabian", out[9]])
            self.assertRegex(out[9], hora)
            self.assertEqual(out[10], "y sonrie")
            # Un plan que se contiene a si mismo dice ese paso, sin bucle.
            self.assertEqual(out[13], "bucle")
            self.assertRegex(out[14], hora)
            self.assertEqual(out[15:], ["Hasta luego."])
            # Otra sesion: los planes se guardan.
            out = talk("buenos dias", "adios")
            self.assertEqual(out[0], "hola alguien")
            self.assertRegex(out[1], hora)
            self.assertEqual(out[2:], ["y sonrie", "Hasta luego."])
        with tempfile.TemporaryDirectory(prefix="soma_asi_") as tmp:
            r = subprocess.run(
                [sys.executable, "-m", "src.soma", "vmrun", demo,
                 str(Path(tmp) / "a.db")], capture_output=True, text=True,
                input="\n".join([
                    "haz te", "no: hierve agua ; echa te ; sirve la taza",
                    "haz cafe", "no: hierve agua ; echa cafe ; sirve la taza",
                    "compra te", "no: ve a la tienda ; compra te",
                    "compra pan", "no: ve a la tienda ; compra pan",
                    "haz pan", "compra te", "adios"]) + "\n",
                cwd=ROOT, timeout=300, start_new_session=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            # Nunca le enseñaron «haz pan»: el objeto va en su sitio del
            # paso. «compra te» dice su paso «compra te» una sola vez.
            self.assertEqual(r.stdout.splitlines()[-6:], [
                "hierve agua", "echa pan", "sirve la taza",
                "ve a la tienda", "compra te", "Hasta luego."])

    def test_plan_stops_when_a_step_fails(self):
        """Cada paso se comprueba antes del siguiente: una accion que no
        sabe hacer para el plan y no se dicen los pasos de despues."""
        demo = str(EXAMPLES / "asistente.soma")
        with tempfile.TemporaryDirectory(prefix="soma_asi_") as tmp:
            r = subprocess.run(
                [sys.executable, "-m", "src.soma", "vmrun", demo,
                 str(Path(tmp) / "a.db")], capture_output=True, text=True,
                input="\n".join([
                    "despega", "no: saluda ; !vuela ; aterriza",
                    "despega", "adios"]) + "\n",
                cwd=ROOT, timeout=300, start_new_session=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.splitlines()[-4:], [
                "saluda", "(no se hacer vuela)",
                "No he podido con «!vuela»: paro aqui.", "Hasta luego."])


class TestVoice(TestTextBase):
    """escuchar()/decir(): voz dentro del runtime (whisper.cpp y espeak-ng).
    Con un WAV como argumento no hacen falta microfono ni altavoz."""

    def _wav_info(self, path):
        data = Path(path).read_bytes()
        self.assertEqual(data[:4], b"RIFF")
        self.assertEqual(data[8:12], b"WAVE")
        channels, rate = struct.unpack("<HI", data[22:28])
        return channels, rate, len(data) - 44

    def test_decir_writes_wav(self):
        with tempfile.TemporaryDirectory(prefix="soma_voz_") as tmp:
            a, b, c = (str(Path(tmp) / x) for x in ("a.wav", "b.wav", "c.wav"))
            self.assertOutput(
                f'imprimir(decir("Hola, soy Soma.", "{a}"))\n'
                f'decir(42, "{b}")\n'
                f'decir("", "{c}")', ["1"])
            channels, rate, size = self._wav_info(a)
            self.assertEqual((channels, rate), (1, 22050))
            self.assertGreater(size, 22050)       # mas de medio segundo
            self.assertGreater(self._wav_info(b)[2], 0)  # un numero se dice
            self.assertEqual(self._wav_info(c)[2], 0)
        self.assertFails('decir([1, 2], "/tmp/x.wav")', "texto o un numero")
        self.assertFails('decir("hola", "/no/existe/x.wav")',
                         "decir: no se puede crear")
        self.assertRejected('decir()', "decir")
        self.assertRejected('x = escuchar("a.wav", 2)', "escuchar")

    def test_escuchar_errors_and_silence(self):
        self.assertFails('imprimir(escuchar("/no/existe.wav"))',
                         "escuchar: no se puede abrir")
        with tempfile.TemporaryDirectory(prefix="soma_voz_") as tmp:
            bad = Path(tmp) / "malo.wav"
            bad.write_bytes(b"no es audio")
            self.assertFails(f'imprimir(escuchar("{bad}"))', "no es un WAV")
            # Silencio: "" sin llegar a cargar el modelo (si no, whisper
            # se inventa «[Musica]»).
            quiet = Path(tmp) / "silencio.wav"
            header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + 64000,
                                 b"WAVE", b"fmt ", 16, 1, 1, 16000, 32000, 2,
                                 16, b"data", 64000)
            quiet.write_bytes(header + bytes(64000))
            with unittest.mock.patch.dict(os.environ,
                                          SOMA_WHISPER_MODEL="/no/existe"):
                self.assertOutput(f'imprimir("[" + escuchar("{quiet}") + "]")',
                                  ["[]"])
                # Con voz si hace falta: el error lo dice.
                talk = Path(tmp) / "voz.wav"
                self.assertOutput(f'decir("hola", "{talk}")', [])
                self.assertFails(f'escuchar("{talk}")',
                                 "falta el modelo de voz")

    def test_voice_demo_parses(self):
        asm = soma_vm_text((EXAMPLES / "vm_voz_demo.soma").read_text(
            encoding="utf-8"))
        self.assertIn("NATIVE_CALL 43 0 ", asm)   # escuchar()
        self.assertIn("NATIVE_CALL 44 1 ", asm)   # decir(x)

    @unittest.skipIf(_whisper_model() is None,
                     "sin modelo de whisper (make modelos)")
    def test_decir_then_escuchar_round_trip(self):
        # Voz de espeak-ng (robotica): una frase clara y larga se entiende
        # entera; las cortas pueden perder alguna palabra.
        with tempfile.TemporaryDirectory(prefix="soma_voz_") as tmp:
            wav = Path(tmp) / "frase.wav"
            r = self.run_body(
                f'decir("Recuérdame mañana que tengo que llamar a mi hermana '
                f'por la tarde.", "{wav}")\n'
                f'oido = minusculas(escuchar("{wav}"))\n'
                f'imprimir(oido)\n'
                f'imprimir(contiene(oido, "hermana"), '
                f'contiene(oido, "mañana"))')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines()[1:], ["1", "1"], r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
