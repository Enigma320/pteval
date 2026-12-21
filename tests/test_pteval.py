import time
import unittest

import torch
import torch.nn as nn

from pteval import ExecutionTimer, devices, evaluate_models, metrics, tools
from pteval.utils import calflops_exist, classify_pt_error, forward_errors, thop_exist


class ptevalTestCase(unittest.TestCase):

    def test_zero_param(self):
        """Test zero param"""

        model = nn.Sequential()
        print('\n')
        num_par = tools.get_count_par(model, fancy_print=True)['model_1'] #fancy_print=True just for test func fancy_print
        print('\n')
        self.assertEqual(num_par, 0, "it should be zero")

    def test_single_model_param(self):
        """Test sigle model param estimation"""
        model = nn.Sequential(
            nn.Conv2d(8,16,3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        result = tools.get_count_par(model, fancy_print=False)['model_1']
        msg = "it should be 1200 parameters"
        self.assertEqual(result, 1200, msg)

    def test_count_par_details_param(self):
        """Test sigle model param estimation"""
        model = nn.Sequential(
            nn.Conv2d(8,16,3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        result = int(tools.get_count_par_details(model, fancy_print=True, auto_unit=False)['model_1']['Total'])
        msg = "it should be 1200 parameters by using get_count_par_details function"
        self.assertEqual(result, 1200, msg)
        #check consistency
        total_par_count = tools.get_count_par(model, fancy_print=True, auto_unit=False)['model_1']
        total_details = int(tools.get_count_par_details(model, fancy_print=True, auto_unit=False)['model_1']['Total'])
        self.assertEqual(total_par_count, total_details, "two function get_count_par and get_count_par_details should have same total parameter number.")

    def test_multi_model_by_param(self):
        """Test multi model input on the case num param estimation"""
        model1 = nn.Sequential(
            nn.Conv2d(8,16,3),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        model2 = nn.Sequential(
            nn.Conv2d(16,32,3),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        val1 = tools.get_count_par(model1, fancy_print=False)['model_1']
        val2 = tools.get_count_par(model2, fancy_print=False)['model_1']
        self.assertEqual(val2, 4704)

        model_lst =  [model1, model2, model1]
        val_lst = tools.get_count_par(model_lst, False)

        model_dict = {
            'md1':model1,
            'md2':model2,
            'md3':model1,
                      }
        val_dict = tools.get_count_par(model_dict, False)

        msg = "same models should have the same number of parameters "
        self.assertEqual(val_lst['model_1'], val_dict['md1'], msg)
        self.assertEqual(val_dict['md1'], val1, msg)
        self.assertEqual(val_dict['md1'], val_dict['md3'], msg)

    def test_gpu_mem(self):
        """Test GPU memory usage estimation"""
        if torch.cuda.is_available():

            model1 = nn.Sequential(
                nn.Conv2d(8,16,3),
                nn.BatchNorm2d(16),
                nn.ReLU()
            )
            inp1 = torch.rand((1,8,48,48))
            val_lst1 = [tools.get_gpu_mem_usage(model1, fancy_print=False)['model_1'] for i in range(5)]
            val_lst2 = [tools.get_gpu_mem_usage(model1, inp1, fancy_print=False)['model_1'] for i in range(5)]
            for i in range(1,len(val_lst1)):
                self.assertEqual(val_lst1[0], val_lst1[i], "same models should have the same GPU usage")
            for val in val_lst2:
                self.assertGreater(val, val_lst1[0], "models+inputs should have greater GPU usage than model only")

    def test_macs_flops(self):
        """Test macs and flops estimation"""
        if thop_exist() or calflops_exist():
                model1 = nn.Sequential(
                    nn.Conv2d(8,16,3),
                    nn.BatchNorm2d(16),
                    nn.ReLU()
                )
                inp1 = torch.rand((1,8,48,48))
                mac_vals = [tools.get_macs(model1, inp1, fancy_print=False)['model_1'] for i in range(5)]
                for i in range(1,len(mac_vals)):
                    self.assertEqual(mac_vals[0], mac_vals[i], "same models should have the same number of macs")

                if torch.cuda.is_available():
                    model1.to("cuda:0")
                    inp1 = inp1.to("cuda:0")
                    gpu_mac_val = tools.get_macs(model1, inp1, fancy_print=False)['model_1']
                    self.assertEqual(mac_vals[0], gpu_mac_val, "same models whether on different devices should have the same number of macs")
                    model1.to("cpu")
                    inp1 = inp1.to("cpu")

                if calflops_exist():
                    flop_vals = [tools.get_flops(model1, inp1, fancy_print=False)['model_1'] for i in range(5)]
                    for i in range(1,len(flop_vals)):
                        self.assertEqual(flop_vals[0], flop_vals[i], "same models should have the same number of flops")
                    if torch.cuda.is_available():
                        model1.to("cuda:0")
                        inp1 = inp1.to("cuda:0")
                        gpu_flop_val = tools.get_flops(model1, inp1, fancy_print=False)['model_1']
                        self.assertEqual(flop_vals[0], gpu_flop_val, "same models whether on different devices should have the same number of flops")
                        model1.to("cpu")
                        inp1 = inp1.to("cpu")


    def test_model_size(self):
        """Test model size estimation"""
        model1 = nn.Linear(50, 50)
        model2 = nn.Linear(100, 100)

        val1 = tools.get_size(model1, fancy_print=False)['model_1']
        val2 = tools.get_size(model2, fancy_print=False)['model_1']
        self.assertGreater(val2, val1, "bigger models should have model size")

        #multiple model test
        model_lst =  [model1, model2, model1]
        val_lst1 = tools.get_size(model_lst, fancy_print=False)
        self.assertEqual(val_lst1['model_1'], val_lst1['model_3'], "same models should be have the same have model size[two list item of inputs]")

        val_lst2 = [tools.get_size(model1, fancy_print=False)['model_1'] for i in range(5)]

        for val in val_lst2:
            #print(val,'val')
            #print(val1,'val1')
            self.assertEqual(val, val1,"same models should be have the same have model size[[one list of inputs and sigle val]]")


    def test_model_inference_time(self):
        """Test model inference time estimation"""
        model1 = nn.Sequential(
            nn.Conv2d(8,16,3),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        inp1 = torch.rand((1,8,8,8))

        avg_std = tools.get_inference_time(model1, inp1,'cpu', False, 20, 5, 5, precision=4, return_raw_nums=False)['model_1']
        self.assertIsInstance(avg_std, tuple, "get_inference_time should retun a tuple when return_raw_nums is False.")
        val1_avg, val1_std = avg_std
        self.assertIsInstance(val1_avg, float, "get_inference_time avg should be float --- when return_raw_nums is False.")
        self.assertIsInstance(val1_std, float, "get_inference_time std should be float --- when return_raw_nums is False.")
        val_inf_list = tools.get_inference_time(model1, inp1,'cpu', False, 20, 5, 5, precision=2, return_raw_nums=True)['model_1']
        self.assertIsInstance(val_inf_list, list, "get_inference_time should retun a list when return_raw_nums is True.")
        if torch.cuda.is_available():
            val_inf_list = tools.get_inference_time(model1, inp1,'cuda:0', False, 20, 5, 5, precision=2, return_raw_nums=True)['model_1']
            self.assertIsInstance(val_inf_list, list, "get_inference_time should retun a list when return_raw_nums is True, even in cuda!")


    def test_model_full_evaluation(self):
        """Test full evaluation and check the returned results."""
        model1 = nn.Sequential(
            nn.Conv2d(8, 8, 3),
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )

        model2 = nn.Sequential(
            nn.Conv2d(8, 16, 3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )

        model3 = nn.Sequential(
            nn.Conv2d(16, 16, 3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        model4 = nn.Sequential(
            nn.Conv2d(16, 64, 3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3),
        )
        inp1 = torch.rand((1, 8, 24, 24))
        inp2 = torch.rand((1, 16, 8, 8))

        self.assertEqual(tools.get_count_par(model1, fancy_print=False)["model_1"], 600)
        self.assertEqual(tools.get_count_par(model2, fancy_print=False)["model_1"], 3552)
        self.assertEqual(tools.get_count_par(model3, fancy_print=False)["model_1"], 2352)

        model_dict = {
            "md1": model1,
            "md2": model2,
            "md3": model3,
            "md4": model4,
        }
        model_dict2 = {
            "md3": model3,
            "md4": model4,
        }
        inp_dict = {
            "md1": inp1,
            "md2": inp1,
            "md3": inp2,
            "md4": inp2,
        }
        model_lst_inpC8 = [model1, model2, model1]
        frequency = 5
        sk_s = 1
        sk_f = 1
        eval_kwargs = {
            "frequency_inference": frequency,
            "skip_first_inference": sk_s,
            "skip_last_inference": sk_f,
        }

        result = evaluate_models(
            model3, inp2, smart_units_format=False, **eval_kwargs
        )
        self.assertIn("num_par", result)
        self.assertEqual(result["num_par"]["model_1"], 2352)
        self.assertIn("inf_cpu", result)

        result = evaluate_models(
            model3,
            inp2,
            fpass_inp_gpu_mem=False,
            smart_units_format=False,
            **eval_kwargs,
        )
        self.assertEqual(result["num_par"]["model_1"], 2352)

        result = evaluate_models(
            model3, inp2, devices=["cpu"], smart_units_format=False, **eval_kwargs
        )
        self.assertEqual(result["num_par"]["model_1"], 2352)

        result = evaluate_models(model_lst_inpC8, inp1, **eval_kwargs)
        self.assertIn("num_par", result)
        self.assertEqual(set(result["num_par"]), {"model_1", "model_2", "model_3"})

        result = evaluate_models(
            model_lst_inpC8, inp1, smart_units_format=False, **eval_kwargs
        )
        self.assertEqual(
            result["num_par"], {"model_1": 600, "model_2": 3552, "model_3": 600}
        )
        self.assertIn("size", result)

        result = evaluate_models(
            model_lst_inpC8,
            inp1,
            smart_units_format=False,
            precision=2,
            **eval_kwargs,
        )
        self.assertEqual(result["num_par"]["model_2"], 3552)

        result = evaluate_models(
            model_lst_inpC8,
            inp1,
            metrics="num_par",
            smart_units_format=False,
            **eval_kwargs,
        )
        self.assertEqual(list(result), ["num_par"])
        self.assertEqual(result["num_par"]["model_2"], 3552)

        result = evaluate_models(
            model_lst_inpC8,
            inp1,
            metrics=["num_par"],
            smart_units_format=False,
            **eval_kwargs,
        )
        self.assertEqual(
            result,
            {"num_par": {"model_1": 600, "model_2": 3552, "model_3": 600}},
        )

        result = evaluate_models(
            model_lst_inpC8,
            inp1,
            metrics=["num_par", "size"],
            smart_units_format=False,
            **eval_kwargs,
        )
        self.assertEqual(set(result), {"num_par", "size"})
        self.assertEqual(result["num_par"]["model_1"], 600)
        self.assertGreater(result["size"]["model_1"], 0)

        result = evaluate_models(
            model_lst_inpC8, inp1, metrics=metrics.inference_time_CPU, **eval_kwargs
        )
        self.assertEqual(set(result), {"inf_cpu"})
        self.assertIn("±", result["inf_cpu"]["model_1"])

        result = evaluate_models(
            model_lst_inpC8,
            inp1,
            metrics=metrics._all_available_metrics,
            **eval_kwargs,
        )
        self.assertTrue({"num_par", "inf_cpu"}.issubset(result))
        self.assertEqual(set(result["num_par"]), {"model_1", "model_2", "model_3"})

        result = evaluate_models(
            model_lst_inpC8,
            inp1,
            metrics=["num_par"],
            devices=devices.cpu,
            smart_units_format=False,
            **eval_kwargs,
        )
        self.assertEqual(result["num_par"]["model_3"], 600)

        result = evaluate_models(
            model_lst_inpC8,
            inp1,
            metrics=["num_par"],
            devices=devices._all_available_devices,
            smart_units_format=False,
            **eval_kwargs,
        )
        self.assertEqual(set(result["num_par"]), {"model_1", "model_2", "model_3"})

        result = evaluate_models(
            model_lst_inpC8,
            inp1,
            metrics=metrics.inference_time_CPU,
            devices=devices._all_available_devices,
            **eval_kwargs,
        )
        self.assertEqual(set(result), {"inf_cpu"})

        result = evaluate_models(
            model_dict, inp_dict, smart_units_format=False, **eval_kwargs
        )
        self.assertEqual(set(result["num_par"]), {"md1", "md2", "md3", "md4"})
        self.assertEqual(result["num_par"]["md1"], 600)

        result = evaluate_models(
            model_dict2, inp2, smart_units_format=False, **eval_kwargs
        )
        self.assertEqual(set(result["num_par"]), {"md3", "md4"})
        self.assertEqual(result["num_par"]["md3"], 2352)

        if torch.cuda.is_available():
            result = evaluate_models(
                model_lst_inpC8,
                inp1,
                metrics=metrics.inference_time_GPU,
                devices=devices._all_cuda_exist_devices,
                **eval_kwargs,
            )
            self.assertTrue(result)

    ####### from here we go
    def test_ExecutionTimer(self):
        """Test ExecutionTimer"""
        def sample_function(x):
            return x * x

        elapsed, result  = ExecutionTimer.measure_function(sample_function, 5, print_result=True)
        self.assertEqual(result, 25, "ExecutionTimer should return the correct result of the function.")
        self.assertIsInstance(elapsed, float, "ExecutionTimer should return elapsed time as a float.")

        result_dict = ExecutionTimer.benchmark_function(
            sample_function, 5, outlier_threshold=4, print_result=False
        )
        self.assertIsInstance(result_dict, dict)
        self.assertIsInstance(result_dict["avg"], float)
        self.assertIsInstance(result_dict["std"], float)
        self.assertIsInstance(result_dict["var"], float)
        self.assertIsInstance(result_dict["runs"], int)
        self.assertIsInstance(result_dict["times"], list)
        self.assertGreaterEqual(result_dict["avg"], 0.0)
        self.assertEqual(result_dict["runs"], len(result_dict["times"]))

        ExecutionTimer.start()
        time.sleep(0.1)
        elapsed_time = ExecutionTimer.end(True)
        self.assertGreater(elapsed_time, 0.08, "ExecutionTimer should measure elapsed time correctly.")



    def test_input_handler_missing_keys(self):
        """Ensure input_handler removes all models missing inputs without crashing."""
        import warnings

        from pteval.utils import input_handler

        models = {"m1": nn.Linear(4, 2), "m2": nn.Linear(4, 2), "m3": nn.Linear(4, 2)}
        inputs = {"m2": torch.randn(1, 4)}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            input_handler(models, inputs, auto_unpacking=False)
        self.assertEqual(list(models.keys()), ["m2"])
        self.assertEqual(len(caught), 2)

        # Empty models must not raise UnboundLocalError.
        empty_models = {}
        input_handler(empty_models, {}, auto_unpacking=False)
        self.assertEqual(empty_models, {})

    def test_remove_outliers_edge_cases(self):
        """Ensure remove_outliers handles constant values, empty list, and strict thresholds."""
        from pteval.utils import remove_outliers

        self.assertEqual(remove_outliers([]), [])
        self.assertEqual(remove_outliers([1.0, 1.0, 1.0, 1.0]), [1.0, 1.0, 1.0, 1.0])
        # Even a very small threshold must not empty the result list.
        self.assertEqual(remove_outliers([1.0, 2.0, 3.0], threshold=0.0), [1.0, 2.0, 3.0])

    def test_gpu_mem_device_parsing(self):
        """Ensure get_gpu_mem_usage handles uppercase and index-less CUDA strings."""
        if torch.cuda.is_available():
            model = nn.Linear(10, 10)
            mem_no_idx = tools.get_gpu_mem_usage(model, fancy_print=False, device="cuda")["model_1"]
            mem_upper = tools.get_gpu_mem_usage(model, fancy_print=False, device="CUDA:0")["model_1"]
            self.assertEqual(mem_no_idx, mem_upper)

            with self.assertRaises(ValueError):
                tools.get_gpu_mem_usage(model, fancy_print=False, device="cpu")
    def test_classify_pt_error_and_forward_errors(self):
        assert classify_pt_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")) == "OutOfMem"
        assert classify_pt_error(RuntimeError("Expected all tensors to be on the same device")) == "DevErr"
        assert classify_pt_error(RuntimeError("expected scalar type Float but found Half")) == "DtypeErr"
        assert classify_pt_error(RuntimeError("mat1 and mat2 shapes cannot be multiplied (1x4 and 8x2)")) == "BadShape"
        assert classify_pt_error(TypeError("forward() got an unexpected keyword argument 'foo'")) == "BadArgs"
        assert classify_pt_error(RuntimeError("some unknown failure")) == "ERROR"

        # Verify forward_errors passes the Exception object (not a str) so TypeError is caught
        model = nn.Linear(4, 2)
        assert forward_errors(model, torch.randn(1, 8)) == "BadShape"
        assert forward_errors(model, {"bad": "input"}) == "BadArgs"

if __name__ == '__main__':
    unittest.main()
    #ptevalTestCase.test_ExecutionTimer()
    '''
    for run:
    python -m unittest -v tests/test_pteval.py

    '''
