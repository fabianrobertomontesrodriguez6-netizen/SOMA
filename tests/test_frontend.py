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
        self.assertRejected("imprimir(foo(1))", "funcion desconocida: foo")
        self.assertRejected("imprimir(min(1))", "min espera 2")
        self.assertRejected("para i en rango(0, 5, 0) { }", "paso de rango")
        self.assertRejected("x = 3 & 2", "desconocida: &")
        self.assertRejected("si 1 { neuron LIF { } }", "dentro de si")
        self.assertRejected('imprimir("hola")', "expresion")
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
            "fn f(a: texto) { }": "tipo de parametro no soportado",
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

    def test_cli_reports_syntax_error_without_traceback(self):
        with tempfile.TemporaryDirectory(prefix="soma_err_") as tmp:
            path = Path(tmp) / "mal.soma"
            path.write_text("neuron LIF { }\nfn f(a) { retorna b }\n",
                            encoding="utf-8")
            for mode in ("check", "run", "vmrun"):
                r, _ = run_soma_cli(mode, str(path))
                self.assertEqual(r.returncode, 1)
                self.assertEqual(
                    r.stdout.strip(),
                    "Error: Sintaxis error l2:c19: variable no definida: b")
                self.assertEqual(r.stderr, "")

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
