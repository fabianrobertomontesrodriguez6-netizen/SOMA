"""Tests del frontend Python de Soma (lexer, parser, codegen C y `soma run`).

Ejecutar:  python3 tests/test_frontend.py
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.soma.lexer import tokenize  # noqa: E402
from src.soma.parser import parse_soma  # noqa: E402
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
            "example_hh.soma": "4",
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
