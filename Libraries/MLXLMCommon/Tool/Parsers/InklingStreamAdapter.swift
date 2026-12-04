import Foundation

struct InklingToolCallParser: ToolCallParser {
    static let open = "<|content_invoke_tool_json|>"
    static let close = "<|end_message|>"

    let startTag: String? = Self.open
    let endTag: String? = Self.close

    func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        var payload = content.trimmingCharacters(in: .whitespacesAndNewlines)
        if payload.hasPrefix(Self.open) { payload.removeFirst(Self.open.count) }
        if payload.hasSuffix(Self.close) { payload.removeLast(Self.close.count) }
        return Self.decode(payload)
    }

    static func decode(_ payload: String) -> ToolCall? {
        guard
            let object = try? JSONDecoder().decode(
                [String: JSONValue].self, from: Data(payload.utf8)),
            case .string(let name) = object["name"], !name.isEmpty
        else { return nil }

        let arguments: [String: JSONValue]
        switch object["args"] ?? object["arguments"] {
        case .object(let values):
            arguments = values
        case .string(let encoded):
            guard
                let values = try? JSONDecoder().decode(
                    [String: JSONValue].self, from: Data(encoded.utf8))
            else { return nil }
            arguments = values
        default:
            return nil
        }

        return ToolCall(function: .init(name: name, arguments: arguments))
    }
}

/// Inkling uses separate assistant frames for reasoning, text and tool calls.
struct InklingStreamAdapter: TokenStreamDecoder {
    private enum Marker: String, CaseIterable {
        case message = "<|message_model|>"
        case thinking = "<|content_thinking|>"
        case text = "<|content_text|>"
        case xml = "<|content_xml|>"
        case tool = "<|content_invoke_tool_json|>"
        case endMessage = "<|end_message|>"
        case endSampling = "<|content_model_end_sampling|>"
    }

    private let tokenizer: any Tokenizer
    private let markers: [Int: Marker]
    private let tools: [[String: any Sendable]]?
    private let allowedTools: Set<String>
    private let validation: ToolCallValidationPolicy
    private var state = Marker.message
    private var detokenizer: any StreamingDetokenizer
    private var stopFilter: StopStringFilter
    private var toolTokens: [Int] = []
    private var toolOverflow = false

    private(set) var rejectedToolCallCount = 0
    var isInsideReasoning: Bool { state == .thinking }

    init?(
        tokenizer: any Tokenizer, tools: [[String: any Sendable]]?,
        stopStrings: Set<String>, toolCallPolicy: ToolCallPolicy
    ) {
        var markers: [Int: Marker] = [:]
        for marker in Marker.allCases {
            guard let id = tokenizer.convertTokenToId(marker.rawValue),
                markers.updateValue(marker, forKey: id) == nil
            else { return nil }
        }
        self.tokenizer = tokenizer
        self.markers = markers
        self.tools = tools
        allowedTools = HarmonyOutputRouter.allowedToolNames(from: tools) ?? []
        validation = toolCallPolicy.validation
        detokenizer = tokenizer.makeStreamingDetokenizer()
        stopFilter = StopStringFilter(stopStrings: stopStrings)
    }

    mutating func push(_ token: Int, emit: (TokenStreamEvent) -> Bool) -> Bool {
        if let marker = markers[token] {
            if state == .tool {
                guard closeTool(complete: marker == .endMessage, emit: emit) else { return false }
            } else if !flushText(emit: emit) {
                return false
            }
            state = marker
            if marker == .endSampling {
                _ = emit(.stop)
                return false
            }
            return true
        }

        switch state {
        case .thinking, .text, .xml:
            detokenizer.append(token: token)
            return detokenizer.next().map { route($0, emit: emit) } ?? true
        case .tool:
            if toolTokens.count < 16_384 {
                toolTokens.append(token)
            } else {
                toolOverflow = true
            }
            return true
        case .message, .endMessage, .endSampling:
            // The assistant frame header can contain a function name.
            return true
        }
    }

    mutating func finish(emit: (TokenStreamEvent) -> Bool) -> Bool {
        if state == .tool {
            return closeTool(complete: false, emit: emit)
        }
        guard flushText(emit: emit) else { return false }
        return stopFilter.finish().map { emit(.response($0)) } ?? true
    }

    private mutating func flushText(emit: (TokenStreamEvent) -> Bool) -> Bool {
        guard state == .thinking || state == .text || state == .xml else { return true }
        let tail = detokenizer.finish()
        detokenizer = tokenizer.makeStreamingDetokenizer()
        guard let tail else { return true }
        return route(tail, emit: emit)
    }

    private mutating func route(_ text: String, emit: (TokenStreamEvent) -> Bool) -> Bool {
        if state == .thinking { return emit(.reasoning(text)) }
        let result = stopFilter.process(text)
        if let response = result.text, !emit(.response(response)) { return false }
        if result.stopped { _ = emit(.stop) }
        return !result.stopped
    }

    private mutating func closeTool(complete: Bool, emit: (TokenStreamEvent) -> Bool) -> Bool {
        defer {
            toolTokens.removeAll(keepingCapacity: true)
            toolOverflow = false
        }
        let payload = tokenizer.decode(tokenIds: toolTokens, skipSpecialTokens: false)
        guard complete, !toolOverflow else {
            return reject(.incompleteOutput, payload: payload, emit: emit)
        }
        guard let parsed = InklingToolCallParser.decode(payload) else {
            return reject(.malformedSyntax, payload: payload, emit: emit)
        }
        let name = parsed.function.name
        guard allowedTools.contains(name) else {
            return reject(.undeclaredTool, payload: payload, name: name, emit: emit)
        }
        let call = ToolArgumentNormalization.normalize(parsed, tools: tools)
        if validation == .strict,
            case .invalid(let violations) = ToolSchemaValidator.validate(
                arguments: call.function.arguments, forToolNamed: name, in: tools)
        {
            return reject(
                .invalidArguments, payload: payload, name: name,
                detail: ToolSchemaValidator.describe(violations), emit: emit)
        }
        return emit(
            .toolCall(
                ToolCall(
                    function: call.function, id: ToolCallFormat.inkling.generateToolCallID())))
    }

    private mutating func reject(
        _ reason: RejectedToolCall.Reason, payload: String, name: String? = nil,
        detail: String? = nil, emit: (TokenStreamEvent) -> Bool
    ) -> Bool {
        rejectedToolCallCount += 1
        return emit(
            .rejectedToolCall(
                RejectedToolCall(
                    reason: reason, format: .inkling, toolName: name, rawText: payload,
                    detail: detail ?? reason.diagnosticDetail)))
    }
}
