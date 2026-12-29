"""Find source-level TLA constraints before JIT compilation."""

import ast
from collections import Counter
from functools import lru_cache
import inspect
import re


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _dotted(node.value) + "." + node.attr
    return ""


def _reads(node):
    return {part.id for part in ast.walk(node)
            if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Load)}


def _tree(source):
    return ast.parse(source) if isinstance(source, str) else source


def compile_feedback(error, diagnostics=(), *, captured_ir=""):
    """Record recognized compiler failures and the constraints they expose."""
    message = str(error)
    detail = "\n".join(diagnostics)
    if re.search(r"tla\.cube\.mmad_l0 [ab] must have dtype fp16 or bf16\s*$", message):
        return {"kind": "mmad_l0_operand_type", "stage": "frontend",
                "message": "This explicit L0 MMAD frontend accepts only FP16 and BF16 operands. "
                           "INT8 requires HAS_NATIVE_INT8_L0 and a matching compiler and template payload. "
                           "Strict FP32 uses the L1 MMAD route."}
    if "A5 mmadL0 requires matching f16/bf16 to f32 or i8 to i32" in message + detail:
        return {"kind": "mmad_l0_operand_type", "stage": "AffinityHIR",
                "message": "A5 explicit L0 MMAD requires matching FP16/BF16 inputs with FP32 accumulation "
                           "or INT8 inputs with INT32 accumulation. The strict FP32 path uses L1 MMAD"}
    overflow = re.search(r"\bub overflow, requires (\d+) bits while (\d+) bits available\b",
                         message + "\n" + detail, re.IGNORECASE)
    if overflow is not None:
        required, available = map(int, overflow.groups())
        if required > available:
            return {"kind": "ub_capacity_overflow", "required_bits": required, "available_bits": available,
                    "excess_bits": required - available,
                    "message": f"UB allocation needs {required:,} bits with {available:,} available "
                               f"({required - available:,} bits over the limit)"}
    if ("failed to legalize operation 'arith.select'" in detail
            and "unsupported TTIR or pointer use in TLA affinity module" in detail):
        pointer_selects = re.findall(r"(?m)^\s*([^\n]*\barith\.select\b[^\n]*:\s*!tt\.ptr<[^\n]+)$", detail)
        if pointer_selects:
            return {"kind": "runtime_dma_pointer_choice", "pointer_selects": pointer_selects,
                    "message": "Put each DMA view and copy inside its corresponding runtime branch. "
                               "TLA lowering cannot legalize the selected GM pointer here."}
    if ("unsupported pipe type for 'barrier' instruction" in message + detail
            and "--cce-aicore-arch=dav-c310-vec" in message + detail
            and "hivm.hir.pipe_barrier[<PIPE_V>]" in captured_ir):
        return {"kind": "aiv_vector_pipe_barrier", "pipe": "V", "target": "dav-c310-vec",
                "message": "CCE rejected an AIV PIPE_V barrier. Express the actual producer-to-consumer "
                           "dependency with set_flag/wait_flag. For a scalar consumer of SIMD results, use "
                           "V-to-S. See repros/aiv_vector_pipe_barrier.py."}
    if re.search(r"cannot convert <[^>]*\.buffer_access object at [^>]+> of type ", message):
        return {"kind": "buffer_access_alias",
                "message": "A subscripted UB buffer is an address operand, not an assignable value. "
                           "Use tla.subview with the needed extent for an alias or inline-fragment argument."}
    if "simultaneous multiple comparison is not supported" in message:
        node = getattr(error, "node", None)
        result = {"kind": "chained_comparison",
                  "message": "Split the chained comparison into two comparisons joined by and."}
        if isinstance(node, ast.Compare):
            result["line_in_lowered_python"] = node.lineno
            result["expression"] = ast.unparse(node)
        return result
    if ("tla.load_scalar expects an int32 UB buffer" in message
            or "TLA scalar load requires an i32 UB buffer and rank-matched indices" in message):
        return {"kind": "scalar_load_buffer", "space": "ub", "dtype": "int32",
                "message": "This build loads scalar int32 from UB. Stage GM first. For 64-bit IDs, "
                           "preserve and validate both 32-bit words, or normalize the IDs in SIMD."}
    if "valid_extent requires matching view ranks and a valid axis" in message:
        return {"kind": "dma_prefix_axis",
                "message": "Use valid_extent=(axis, length), with a zero-based axis and matching view ranks. "
                           "A column prefix of a 2-D DMA uses valid_extent=(1, live_columns)."}
    if ("_semantic` argument must be provided outside of JIT functions" in message
            and re.search(r"\.vld2\([^\n]*\n[^\S\n]*\^", message)):
        return {"kind": "vld2_runtime_offset",
                "message": "For a runtime DINTLV offset, issue two vlds at adjacent register "
                           "offsets and pass them to vdintlv. See repros/vld2_runtime_offset.py."}
    pattern = re.search(r"(?:invalid pge|unknown predicate) pattern '([^']+)'", message)
    if pattern is not None:
        return {"kind": "unsupported_pge_pattern", "pattern": pattern[1],
                "message": "A compile-time length still needs a supported pge pattern. "
                           "For an arbitrary prefix use vcmps(vci(0), length, op=CMP.LT) "
                           "with the lane width of the consuming operation."}
    duplicate = re.search(r"(\w+) is already defined\. constexpr cannot be reassigned", message)
    if duplicate is not None:
        return {"kind": "repeated_constexpr_assignment", "variable": duplicate[1],
                "message": "Declare the constexpr once outside the loop. For a value derived from "
                           "a tl.static_range index use ordinary assignment and let unrolling specialize it."}
    stack = re.search(r"The total stack object size \((\d+)\) exceeded vf stack size \((\d+)\)", message)
    if stack is not None:
        return {"kind": "vf_stack_overflow", "stack_bytes": int(stack[1]), "stack_limit_bytes": int(stack[2]),
                "message": "Reduce simultaneously live vector values or split the vector function. "
                           "The backend is reporting its stack allocation after register spilling."}
    static_bound = re.search(r"used as tl\.static_range (start|end|step) value is not a constexpr", message)
    if static_bound is not None:
        return {"kind": "static_range_runtime_bound", "bound": static_bound[1],
                "message": "Write the bound directly from the constexpr parameters and enclosing static "
                           "loop indices. Use range if the bound is runtime."}
    simd_scalar = re.search(r"scalar dtype (\w+) does not match src dtype (\w+)", message)
    if simd_scalar is not None:
        actual, expected = simd_scalar.groups()
        return {"kind": "simd_scalar_dtype_mismatch", "actual_dtype": actual, "expected_dtype": expected,
                "message": f"Cast the scalar operand from {actual} to tl.{expected} before this SIMD operation."}
    conflict = re.search(r"Loop carried variable (\w+) changed type", message)
    if conflict is None:
        return None
    variable = conflict[1]
    source = getattr(error, "src", None)
    sites = []
    if source:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            tree = None
        for loop in ast.walk(tree) if tree is not None else ():
            if (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
                    and loop.target.id == variable and isinstance(loop.iter, ast.Call)):
                iterator = _dotted(loop.iter.func)
                if iterator in ("range", "tl.range", "tl.static_range"):
                    sites.append({"line": loop.lineno, "iterator": iterator})
    return {
        "kind": "changed_loop_carried_type",
        "variable": variable,
        "loop_sites_in_lowered_python": sorted(sites, key=lambda item: item["line"]),
        "message": "Use distinct names for static and dynamic loop indices. "
                   "If the variable is explicitly reassigned, keep its device type constant across iterations.",
    }


def _runtime_names(function):
    arguments = function.args.posonlyargs + function.args.args + function.args.kwonlyargs
    runtime = {arg.arg for arg in arguments if _dotted(arg.annotation) != "tl.constexpr"}
    assignments = []
    for node in ast.walk(function):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            iterator = _dotted(node.iter.func) if isinstance(node.iter, ast.Call) else ""
            if iterator in ("range", "tl.range"):
                runtime.add(node.target.id)
        if isinstance(node, ast.Assign):
            targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if any(isinstance(part, ast.Call) and _dotted(part.func) in ("tl.program_id", "tla.sub_block_id")
                   for part in ast.walk(node.value)):
                runtime.update(targets)
            reads = _reads(node.value)
            assignments.extend((name, reads) for name in targets)
    previous = set()
    while previous != runtime:
        previous = runtime.copy()
        for name, reads in assignments:
            if reads & runtime:
                runtime.add(name)
    return runtime


def runtime_attribute_issues(source):
    """Report definite source dependencies without imposing a general type checker."""
    issues = []
    for function in ast.walk(_tree(source)):
        if not isinstance(function, ast.FunctionDef) or "tla.jit" not in map(_dotted, function.decorator_list):
            continue
        runtime = _runtime_names(function)
        for call in ast.walk(function):
            if isinstance(call, ast.Assign) and isinstance(call.value, ast.Call):
                constructor = call.value
                if _dotted(constructor.func) in ("tla.LoadGM2UBParams", "tla.StoreUB2GMParams"):
                    for argument in constructor.keywords:
                        if argument.arg != "valid_extent":
                            continue
                        inputs = sorted(_reads(argument.value) & runtime)
                        if inputs:
                            issues.append({
                                "line": call.lineno, "attribute": "assigned DMA valid_extent",
                                "runtime_inputs": inputs,
                                "message": "Construct the DMA parameter object inline in the copy call.",
                            })
            if not isinstance(call, ast.Call):
                continue
            target = _dotted(call.func)
            if target == "tla.simd.pge":
                arguments = list(zip(("n", "lanes"), call.args))
                arguments.extend((item.arg, item.value) for item in call.keywords if item.arg in ("n", "lanes"))
                for flag, value in arguments:
                    inputs = sorted(_reads(value) & runtime)
                    if inputs:
                        issues.append({"line": value.lineno, "attribute": f"pge {flag}", "runtime_inputs": inputs,
                                       "message": "For a runtime prefix, compare vci(0) against the length with vcmps."})
            for keyword in call.keywords:
                attribute = keyword.arg
                value = keyword.value
                if target in ("tla.cube.mmad", "tla.mmad") and attribute == "clear_accum":
                    message = "Place the first and later MMAD calls in separate branches with literal flags."
                elif (target in ("tla.LoadGM2UBParams", "tla.StoreUB2GMParams") and attribute == "valid_extent"
                      and isinstance(value, (ast.Tuple, ast.List))
                      and not any(isinstance(item, ast.Starred) for item in value.elts)):
                    if len(value.elts) != 2:
                        issues.append({"line": value.lineno, "attribute": attribute, "runtime_inputs": [],
                                       "message": "DMA valid_extent requires two items (axis, length)."})
                        continue
                    value = value.elts[0]
                    message = "Use a fixed axis in valid_extent=(axis, length). Use a static subview for the other tail."
                else:
                    continue
                inputs = sorted(_reads(value) & runtime)
                if inputs:
                    issues.append({"line": value.lineno, "attribute": attribute, "runtime_inputs": inputs,
                                   "message": message})
    return issues


_CONSTANT_EXPRESSIONS = (ast.Name, ast.Constant, ast.BinOp, ast.UnaryOp)


def _simd_constexpr_escape_issues(nodes, arguments):
    bindings = Counter(node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    bindings.update(arg.arg for arg in arguments)
    for scope in nodes:
        if not isinstance(scope, ast.With) or not any(
                isinstance(item.context_expr, ast.Call) and _dotted(item.context_expr.func) == "tla.scope.simd"
                for item in scope.items):
            continue
        for declaration in ast.walk(scope):
            if not (isinstance(declaration, ast.AnnAssign) and _dotted(declaration.annotation) == "tl.constexpr"
                    and isinstance(declaration.target, ast.Name) and bindings[declaration.target.id] == 1):
                continue
            name = declaration.target.id
            first_read = min((node.lineno for node in nodes if isinstance(node, ast.Name) and node.id == name
                              and isinstance(node.ctx, ast.Load) and node.lineno > scope.end_lineno), default=None)
            if first_read is not None:
                yield {"line": first_read, "message": f"constexpr {name} is local to the SIMD scope at line "
                       f"{scope.lineno}. Declare it in the enclosing scope if both regions use it."}


def constexpr_issues(source):
    """Find scalar casts and invalid constexpr declarations before compilation."""
    issues = []
    for function in ast.walk(_tree(source)):
        if not isinstance(function, ast.FunctionDef):
            continue
        decorators = {_dotted(decorator) for decorator in function.decorator_list}
        if not decorators & {"tla.jit", "triton.jit"}:
            continue
        arguments = function.args.posonlyargs + function.args.args + function.args.kwonlyargs
        constants = {arg.arg for arg in arguments if _dotted(arg.annotation) == "tl.constexpr"}
        nodes = tuple(ast.walk(function))
        for node in nodes:
            if not (isinstance(node, ast.For) and isinstance(node.target, ast.Name)
                    and isinstance(node.iter, ast.Call) and _dotted(node.iter.func) == "tl.static_range"):
                continue
            constants.add(node.target.id)
            args = node.iter.args
            if args and all(isinstance(arg, ast.Constant) and type(arg.value) is int for arg in args):
                bounds = [arg.value for arg in args]
                if len(bounds) == 3 and bounds[2] == 0:
                    continue
                if len(bounds) <= 3 and len(range(*bounds)) >= 2:
                    issues.extend({"line": child.lineno,
                                   "message": "An explicit constexpr declaration repeats in an unrolled loop. "
                                              "Inline the expression or declare it outside the loop."}
                                  for child in ast.walk(node) if isinstance(child, ast.AnnAssign)
                                  and _dotted(child.annotation) == "tl.constexpr")
        if "tla.jit" not in decorators:
            continue
        issues.extend(_simd_constexpr_escape_issues(nodes, arguments))
        for node in nodes:
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to"):
                continue
            value = node.func.value
            expression = (part for part in ast.walk(value) if isinstance(part, ast.expr))
            if _reads(value) <= constants and all(isinstance(part, _CONSTANT_EXPRESSIONS) for part in expression):
                issues.append({"line": node.lineno,
                               "message": "The receiver of .to() is a compile-time Python scalar. "
                                          "Use tl.full((), value, dtype) to create a cast scalar tensor."})
    return issues


def _tla_calls(source):
    for call in ast.walk(_tree(source)):
        symbol = _dotted(call.func) if isinstance(call, ast.Call) else ""
        if symbol.startswith("tla."):
            yield call, symbol


def _tla_capability_guards(tree):
    """Track calls inside module-level positive hasattr guards."""
    guards = {}
    for statement in tree.body:
        if not isinstance(statement, ast.If):
            continue
        test = statement.test
        checks = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else [test]
        required = []
        for check in checks:
            if (not isinstance(check, ast.Call) or _dotted(check.func) != "hasattr"
                    or len(check.args) != 2 or check.keywords):
                break
            owner, member = check.args
            module = _dotted(owner)
            if (module != "tla" and not module.startswith("tla.")) or (
                    not isinstance(member, ast.Constant) or not isinstance(member.value, str)):
                break
            required.append(f"{module}.{member.value}")
        else:
            for child in statement.body:
                for call, _ in _tla_calls(child):
                    guards[id(call)] = tuple(required)
    return guards


def _installed_tla_api(tla_module, symbol):
    current = tla_module
    for part in symbol.split(".")[1:]:
        try:
            current = getattr(current, part)
        except AttributeError:
            return False
    return True


def _calls_for_installed_tla(calls, guards, tla_module):
    return tuple((call, symbol) for call, symbol in calls
                 if all(not _installed_tla_api(tla_module, requirement.rsplit(".", 1)[0])
                        or _installed_tla_api(tla_module, requirement)
                        for requirement in guards.get(id(call), ())))


def _literal_simd_store_issues(calls):
    """Check normal stores when an inline bitcast explicitly fixes the value width."""
    for call, symbol in calls:
        if symbol != "tla.simd.vsts":
            continue
        keywords = {arg.arg: arg.value for arg in call.keywords}
        value = keywords.get("val", call.args[-1] if len(call.args) in (2, 3) else None)
        if not isinstance(value, ast.Call) or _dotted(value.func) != "tla.simd.vbitcast":
            continue
        dtype = value.args[1] if len(value.args) == 2 else next(
            (arg.value for arg in value.keywords if arg.arg == "dtype_str"), None)
        if not isinstance(dtype, ast.Constant) or not isinstance(dtype.value, str):
            continue
        width = re.fullmatch(r"(?:[uibf]|[us]i|[ub]?int|b?float|bf)(8|16|32|64)", dtype.value)
        distribution = keywords.get("dist", ast.Constant(None))
        if not width or not isinstance(distribution, ast.Constant):
            continue
        name = "NORM_B32" if distribution.value is None else distribution.value
        if name in ("NORM_B16", "NORM_B32") and name != f"NORM_B{width[1]}":
            yield (call.lineno, f"SIMD store {name} has a {width[1]}-bit value ({dtype.value}). "
                   f"Use the normal store distribution for the value width.")


def _simd_gather_issues(calls):
    for call, symbol in calls:
        if symbol != "tla.simd.vgather":
            continue
        base = call.args[0] if call.args else next(
            (kw.value for kw in call.keywords if kw.arg == "ptr"), None)
        if isinstance(base, ast.Subscript) and isinstance(base.slice, ast.Tuple) and len(base.slice.elts) != 1:
            yield call.lineno, ("SIMD vgather requires a contiguous 1D UB buffer and one base offset. "
                                "Flatten the buffer and add the field offset to the gather indices.")


def missing_tla_api_issues(source, tla_module):
    """Compare statically named calls with the TLA module that will run them."""
    tree = _tree(source)
    calls = _calls_for_installed_tla(_tla_calls(tree), _tla_capability_guards(tree), tla_module)
    return _missing_tla_api_issues(calls, tla_module)


def _missing_tla_api_issues(calls, tla_module):
    issues = []
    for call, symbol in calls:
        if not _installed_tla_api(tla_module, symbol):
            issues.append({"line": call.lineno, "symbol": symbol})
    return issues


def scalar_load_signature_issues(source, tla_module):
    """Detect a scalar-load signature mismatch against the import that will run."""
    tree = _tree(source)
    calls = _calls_for_installed_tla(_tla_calls(tree), _tla_capability_guards(tree), tla_module)
    return _scalar_load_signature_issues(calls, tla_module)


def _scalar_load_signature_issues(calls, tla_module):
    try:
        signature = inspect.signature(tla_module.load_scalar)
    except (AttributeError, TypeError, ValueError):
        return []
    issues = []
    for call, symbol in calls:
        if symbol != "tla.load_scalar":
            continue
        if any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
            continue
        try:
            signature.bind(*call.args, **{kw.arg: kw.value for kw in call.keywords})
        except TypeError as error:
            issues.append({"line": call.lineno, "symbol": symbol,
                           "installed_signature": str(signature), "message": str(error)})
    return issues


def _simd_part_issues(calls, tla_module):
    # Use the selector check from the installed front end so newer support is respected.
    try:
        simd = tla_module.simd
        check_part = simd.ss.check_part
    except AttributeError:
        return
    positions = {"tla.simd.vunpack": 3, "tla.simd.vcvt": 5}
    for call, symbol in calls:
        position = positions.get(symbol)
        if position is None:
            continue
        arg = next((kw.value for kw in call.keywords if kw.arg == "part"), None)
        if (arg is None and len(call.args) > position
                and not any(isinstance(a, ast.Starred) for a in call.args[:position + 1])):
            arg = call.args[position]
        if isinstance(arg, ast.Constant):
            value = arg.value
        elif _dotted(arg).startswith("tla.simd.PART."):
            value = getattr(getattr(simd, "PART", None), arg.attr, None)
            if value is None:
                continue
        else:
            continue
        try:
            check_part(value)
        except ValueError as error:
            yield arg.lineno, f"installed {symbol} rejects part={value!r} ({error})"


def _comparison_issues(source):
    for function in ast.walk(_tree(source)):
        if not isinstance(function, ast.FunctionDef) or "tla.jit" not in map(_dotted, function.decorator_list):
            continue
        for node in ast.walk(function):
            if not isinstance(node, ast.Compare):
                continue
            if len(node.ops) > 1:
                yield node.lineno, (f"chained TLA comparison {ast.unparse(node)}. "
                                    "Split it into comparisons joined by and.")
            elif any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                yield node.lineno, (f"TLA membership comparison {ast.unparse(node)}. "
                                    "Use explicit equality or inequality comparisons in the JIT function.")


def _fragment_issues(tree):
    decorators = {binding.name: binding.asname or binding.name
                  for node in tree.body if isinstance(node, ast.ImportFrom)
                  and node.module == "experiments.operators.tla_inline"
                  for binding in node.names}
    if "fragment" not in decorators or "expand_fragments" not in decorators:
        return
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    fragments = {fn.name: fn for fn in functions if decorators["fragment"] in map(_dotted, fn.decorator_list)}
    pending = [fn for fn in functions if decorators["expand_fragments"] in map(_dotted, fn.decorator_list)]
    seen = set()
    while pending:
        fn = pending.pop()
        if fn in seen:
            continue
        seen.add(fn)
        for parent in ast.walk(fn):
            for call in ast.iter_child_nodes(parent):
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                    continue
                helper = fragments.get(call.func.id)
                if helper is None:
                    continue
                pending.append(helper)
                if call.keywords:
                    yield call.lineno, f"call TLA fragment {helper.name} with positional arguments"
                if not any(isinstance(argument, ast.Starred) for argument in call.args):
                    maximum = len(helper.args.args)
                    minimum = maximum - len(helper.args.defaults)
                    if not minimum <= len(call.args) <= maximum:
                        yield call.lineno, (f"TLA fragment {helper.name} expects {minimum} to {maximum} "
                                            f"positional arguments, got {len(call.args)}")
                if isinstance(parent, (ast.Assign, ast.Expr)) and parent.value is call:
                    continue
                # Assigning a fragment result converts its last return to an assignment.
                if fn in fragments.values() and parent is fn.body[-1] and isinstance(parent, ast.Return):
                    continue
                yield call.lineno, f"assign the result of {helper.name}(...) before using it inside another expression"


def validate_device_comparisons(path, *, source=None):
    """Reject unsupported comparisons in TLA functions and inlined fragments."""
    if path.suffix != ".py":
        return
    errors = [f"{path}:{lineno}: {message}" for lineno, message in
              _comparison_issues(path.read_text() if source is None else source)]
    if errors:
        raise ValueError("\n".join(errors))


def _simd_index_width_issues(tree):
    """Match definite i32-register and i64 sub-block operands in one function."""
    preserves_index = {"vshrs", "vand", "vadds", "vmuls"}

    def has_type(value, wanted, definitions):
        if isinstance(value, ast.Name):
            definition = definitions.get(value.id)
            return (definition is not None and definition.lineno < value.lineno
                    and has_type(definition, wanted, definitions))
        if isinstance(value, ast.BinOp) and wanted == "sub-block":
            lhs, rhs = value.left, value.right
            if type(value.op) in (ast.Add, ast.Sub, ast.Mult):
                for tracked, literal in ((lhs, rhs), (rhs, lhs)):
                    if (isinstance(literal, ast.Constant) and type(literal.value) is int
                            and has_type(tracked, wanted, definitions)):
                        return True
            return False
        if not isinstance(value, ast.Call):
            return False
        name = _dotted(value.func)
        if wanted == "sub-block":
            return name in ("tla.sub_block_id", "tla.sync.sub_block_id")
        if name == "tla.simd.vci":
            return True
        module, _, op = name.rpartition(".")
        return (module == "tla.simd" and op in preserves_index and value.args
                and has_type(value.args[0], wanted, definitions))

    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef) or "tla.jit" not in map(_dotted, function.decorator_list):
            continue
        stores = Counter(node.id for node in ast.walk(function)
                         if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
        definitions = {target.id: node.value for node in ast.walk(function) if isinstance(node, ast.Assign)
                       for target in node.targets if isinstance(target, ast.Name) and stores[target.id] == 1}
        for call, symbol in _tla_calls(function):
            if symbol not in ("tla.simd.vadds", "tla.simd.vmuls"):
                continue
            operands = dict(zip(("src", "scalar"), call.args))
            operands.update({arg.arg: arg.value for arg in call.keywords})
            if (has_type(operands.get("src"), "lane-index", definitions)
                    and has_type(operands.get("scalar"), "sub-block", definitions)):
                yield call.lineno, (f"{symbol} mixes an int32 lane index with an int64 sub-block scalar. "
                                    "Cast the sub-block ID to tl.int32 before the index arithmetic.")


def _vector_barrier_issues(tree):
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef) or "tla.jit" not in map(_dotted, function.decorator_list):
            continue
        for scope in function.body:
            if not isinstance(scope, ast.With) or not any(
                    isinstance(item.context_expr, ast.Call) and _dotted(item.context_expr.func) == "tla.scope.vector"
                    for item in scope.items):
                continue
            for statement in scope.body:
                call = statement.value if isinstance(statement, ast.Expr) else None
                if (isinstance(call, ast.Call) and _dotted(call.func) == "tla.sync.barrier"
                        and len(call.args) == 1 and _dotted(call.args[0]) in ("PIPE.V", "tla.sync.PIPE.V")):
                    yield call.lineno, ("CCE rejects PIPE_V barriers in Ascend 950 AIV scopes. "
                                        "For dependent SIMD stores and loads, use tla.simd.membar('VST_VLD'). "
                                        "Use set_flag/wait_flag for dependencies across pipes.")


@lru_cache(maxsize=32)
def _static_source_analysis(source):
    tree = ast.parse(source)
    errors = list(_comparison_issues(tree)) + list(_fragment_issues(tree))
    errors.extend(_simd_index_width_issues(tree))
    errors.extend(_vector_barrier_issues(tree))
    for issue in runtime_attribute_issues(tree):
        inputs = issue["runtime_inputs"]
        prefix = f"{issue['attribute']} uses runtime values {', '.join(inputs)}. " if inputs else ""
        errors.append((issue["line"], prefix + issue["message"]))
    errors.extend((issue["line"], issue["message"]) for issue in constexpr_issues(tree))
    calls = tuple(_tla_calls(tree))
    errors.extend(_literal_simd_store_issues(calls))
    errors.extend(_simd_gather_issues(calls))
    return tuple(sorted(set(errors))), calls, _tla_capability_guards(tree)


def _source_issues(source, tla_module=None):
    static, calls, guards = _static_source_analysis(source)
    if tla_module is None:
        return static
    errors = list(static)
    calls = _calls_for_installed_tla(calls, guards, tla_module)
    errors.extend((issue["line"], f"{issue['symbol']} is missing from the installed TLA module")
                  for issue in _missing_tla_api_issues(calls, tla_module))
    errors.extend((issue["line"], f"installed {issue['symbol']}{issue['installed_signature']} "
                   f"cannot bind this call ({issue['message']})")
                  for issue in _scalar_load_signature_issues(calls, tla_module))
    errors.extend(_simd_part_issues(calls, tla_module))
    return tuple(sorted(set(errors)))


def validate_source(path, tla_module=None, *, source=None):
    if source is None:
        source = path.read_text()
    # Frozen dependency paths change between receipts. Static checks can be
    # reused for identical contents, while installed API checks run each time.
    errors = _source_issues(source, tla_module)
    if errors:
        raise ValueError("\n".join(f"{path}:{lineno}: {message}" for lineno, message in errors))



def dependency_api_issues(files, tla_module):
    """Report missing installed TLA symbols in frozen Python imports.

    This is advisory by default: the import snapshot can contain optional
    kernels that are never selected by a given input. It must not be treated
    as proof that a recorded case will fail or that a device launch is safe.
    """
    issues = []
    for name, path in sorted(files.items()):
        if path.suffix != ".py":
            continue
        _, calls, guards = _static_source_analysis(path.read_text())
        calls = _calls_for_installed_tla(calls, guards, tla_module)
        for issue in _missing_tla_api_issues(calls, tla_module):
            issues.append({"dependency": name, **issue})
    return issues

def main():
    """Run the same source checks as the official pair runner without opening a device."""
    import argparse
    import json
    from hashlib import sha256
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from time import monotonic

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--dependencies", type=Path,
                        help="Freeze the trial dependency root and report its file hashes and missing TLA APIs.")
    parser.add_argument("--require-dependency-api", action="store_true",
                        help="Fail on missing installed APIs in any frozen dependency (including optional paths).")
    args = parser.parse_args()
    if args.require_dependency_api and args.dependencies is None:
        parser.error("--require-dependency-api requires --dependencies")
    candidate = args.candidate.resolve()
    if candidate.suffix != ".py" or not candidate.is_file():
        parser.error(f"Expected a Python candidate file: {candidate}")

    from triton.language.extra import tla

    started = monotonic()
    contents = candidate.read_bytes()
    result = {"candidate": str(candidate), "sha256": sha256(contents).hexdigest(),
              "tla": tla.__file__}
    try:
        validate_source(candidate, tla, source=contents.decode())
        if args.dependencies is not None:
            from .official import stage_operator_imports

            with TemporaryDirectory(prefix="tla-source-check-") as directory:
                files = stage_operator_imports(args.dependencies.resolve(), Path(directory), candidate)
                result["dependency_hashes"] = {
                    name: sha256(path.read_bytes()).hexdigest() for name, path in sorted(files.items())
                }
                result["dependency_api_issues"] = dependency_api_issues(files, tla)
                if args.require_dependency_api and result["dependency_api_issues"]:
                    raise ValueError("\n".join(
                        f"{issue['dependency']}:{issue['line']}: {issue['symbol']} is missing from the installed TLA module"
                        for issue in result["dependency_api_issues"]))
    except (OSError, SyntaxError, ValueError) as error:
        result.update(ok=False, error=str(error))
    else:
        result["ok"] = True
    result["check_seconds"] = monotonic() - started
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
