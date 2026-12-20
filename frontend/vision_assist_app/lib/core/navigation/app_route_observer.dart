import 'package:flutter/widgets.dart';

/// Notifies [RouteAware] screens when another page route covers or uncovers
/// them.
///
/// Registered with the app router in `createAppRouter`. Only [PageRoute]s are
/// tracked, so dialogs and bottom sheets shown over a screen do not count as
/// covering it.
final RouteObserver<PageRoute<dynamic>> appRouteObserver =
    RouteObserver<PageRoute<dynamic>>();
